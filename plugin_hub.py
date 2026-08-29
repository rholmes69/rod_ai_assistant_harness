"""
plugin_hub.py — a small plugin layer for the ROD.AI harness.

Not a microkernel. Plugins are single .py files under ./plugins/ that define a
module-level `NAME`, an optional `DESCRIPTION`, and a `register(hub)` function.
`register` uses the `hub` to hook into a fixed set of extension points:

    @hub.command("/weather", help="...")        -> a streaming slash command
    def handler(spec, ctx): yield {...}

    @hub.context_provider                        -> extra system-context text
    def note(model, working_dir): return "..."

    @hub.on("chat.done")                         -> lifecycle event listener
    def cb(payload): ...

    hub.add_nav_item("Weather", "/plugin/weather/panel")
    @hub.page("weather", "panel")                -> html served at /plugin/weather/panel
    def panel(args): return "<h1>hi</h1>"

    hub.register_model_adapter("acme/", AcmeAdapter())   -> a new model backend

    @hub.on_dispose
    def cleanup(): ...                           -> run before reload/unload

Enable/disable and URL sources live in ./plugins/config.json. Everything is
best-effort: a broken plugin is skipped with its error recorded, never crashes
the harness.
"""

import importlib.util
import json
import sys
import traceback
from pathlib import Path


class _Ctx:
    """The service handle passed to a command handler. Thin on purpose."""

    def __init__(self, hub, *, model=None, working_dir=None):
        self.hub = hub
        self.model = model
        self.working_dir = working_dir

    def ask(self, prompt, *, system="", model=None, timeout=180):
        import agent_memory as am
        return am.ask_qwen(prompt, context=system, model=model or self.model,
                           timeout=timeout, kind="plugin")

    def ask_stream(self, prompt, *, system="", model=None, timeout=180):
        import agent_memory as am
        return am.ask_qwen_stream(prompt, context=system, model=model or self.model,
                                  timeout=timeout, kind="plugin")

    def db(self):
        import agent_memory as am
        return am.get_connection()

    def emit(self, event, payload=None):
        self.hub.emit(event, payload or {})


class PluginHub:
    def __init__(self, plugins_dir: Path):
        self.dir = Path(plugins_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.dir / "config.json"
        self._reset()

    # ---- registries -----------------------------------------------------
    def _reset(self):
        self.commands = {}          # "/name" -> {"handler", "help", "plugin"}
        self.context_providers = []  # [(plugin, fn)]
        self.listeners = {}         # event -> [(plugin, fn)]
        self.nav_items = []         # [{"label", "url", "plugin"}]
        self.pages = {}             # (plugin_name, path) -> fn(args)->html
        self.model_adapters = []    # [(prefix, adapter, plugin)]
        self.disposers = []         # [(plugin, fn)]
        self.loaded = {}            # name -> {"description", "source", "error", "ok"}
        self._current = None        # plugin name being registered

    # ---- config -------------------------------------------------------------
    def _load_config(self) -> dict:
        if self.config_path.exists():
            try:
                return json.loads(self.config_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass
        return {"enabled": [], "sources": {}}

    def _save_config(self, cfg: dict):
        self.config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # ---- discovery + load -------------------------------------------------
    def _discover(self) -> list[str]:
        out = []
        for p in sorted(self.dir.glob("*.py")):
            if p.stem.startswith(("_", ".")):
                continue
            out.append(p.stem)
        return out

    def load(self):
        """Run all disposers, clear registries, re-import every enabled plugin."""
        for _plugin, fn in self.disposers:
            try:
                fn()
            except Exception:
                pass
        self._reset()

        cfg = self._load_config()
        enabled = set(cfg.get("enabled", []))
        for name in self._discover():
            entry = {"description": "", "source": cfg.get("sources", {}).get(name, "local"),
                     "error": None, "ok": False, "enabled": name in enabled}
            self.loaded[name] = entry
            if name not in enabled:
                continue
            path = self.dir / f"{name}.py"
            try:
                mod = self._import(name, path)
                entry["description"] = getattr(mod, "DESCRIPTION", "") or ""
                reg = getattr(mod, "register", None)
                if not callable(reg):
                    raise RuntimeError("no register(hub) function")
                self._current = name
                reg(self)
                self._current = None
                entry["ok"] = True
            except Exception:
                entry["error"] = traceback.format_exc(limit=3)
                self._current = None

    def _import(self, name, path):
        mod_name = f"rodai_plugin_{name}"
        sys.modules.pop(mod_name, None)   # force a fresh import on reload
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    # ---- hook-point API (used by plugins) --------------------------------
    def command(self, prefix: str, help: str = ""):
        prefix = prefix if prefix.startswith("/") else "/" + prefix
        def deco(fn):
            self.commands[prefix] = {"handler": fn, "help": help, "plugin": self._current}
            return fn
        return deco

    def context_provider(self, fn):
        self.context_providers.append((self._current, fn))
        return fn

    def on(self, event: str):
        def deco(fn):
            self.listeners.setdefault(event, []).append((self._current, fn))
            return fn
        return deco

    def on_dispose(self, fn):
        self.disposers.append((self._current, fn))
        return fn

    def add_nav_item(self, label: str, url: str):
        self.nav_items.append({"label": label, "url": url, "plugin": self._current})

    def page(self, plugin_slug: str, path: str):
        def deco(fn):
            self.pages[(plugin_slug, path.strip("/"))] = fn
            return fn
        return deco

    def register_model_adapter(self, prefix: str, adapter):
        self.model_adapters.append((prefix, adapter, self._current))

    # ---- runtime hooks (used by the harness) ----------------------------
    def context_note(self, model=None, working_dir=None) -> str:
        parts = []
        for _plugin, fn in self.context_providers:
            try:
                t = fn(model, working_dir)
                if t:
                    parts.append(str(t).strip())
            except Exception:
                pass
        return ("\n\n--- plugin context ---\n" + "\n\n".join(parts)) if parts else ""

    def emit(self, event: str, payload: dict):
        for _plugin, fn in self.listeners.get(event, []):
            try:
                fn(payload)
            except Exception:
                pass

    def adapter_for(self, model: str):
        for prefix, adapter, _plugin in self.model_adapters:
            if model and model.startswith(prefix):
                return adapter
        return None

    def adapter_models(self) -> list[dict]:
        out = []
        for _prefix, adapter, _plugin in self.model_adapters:
            try:
                for m in adapter.list_models():
                    out.append({"name": m, "capabilities": ["completion"]})
            except Exception:
                pass
        return out

    def run_command(self, prefix: str, spec: str, *, model=None, working_dir=None):
        entry = self.commands.get(prefix)
        if not entry:
            yield {"type": "error", "error": f"unknown command: {prefix}"}
            return
        ctx = _Ctx(self, model=model, working_dir=working_dir)
        try:
            for ev in entry["handler"](spec, ctx):
                yield ev
        except Exception as e:
            yield {"type": "error", "error": f"{prefix} failed: {e}"}

    def render_page(self, plugin_slug: str, path: str, args: dict):
        fn = self.pages.get((plugin_slug, path.strip("/")))
        if not fn:
            return None
        return fn(args)

    # ---- management (used by the settings UI) --------------------------
    def summary(self) -> list[dict]:
        return [{"name": n, **v, "commands": [p for p, e in self.commands.items()
                                              if e["plugin"] == n]}
                for n, v in sorted(self.loaded.items())]

    def set_enabled(self, name: str, enabled: bool):
        cfg = self._load_config()
        en = set(cfg.get("enabled", []))
        en.add(name) if enabled else en.discard(name)
        cfg["enabled"] = sorted(en)
        self._save_config(cfg)
        self.load()

    def add_from_url(self, url: str):
        import re
        import requests
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        src = r.text
        m = re.search(r"""^NAME\s*=\s*['"]([A-Za-z0-9_\-]+)['"]""", src, re.M)
        if not m:
            raise ValueError("plugin file must define NAME = \"...\" at module level")
        name = m.group(1)
        if "def register" not in src:
            raise ValueError("plugin file must define register(hub)")
        (self.dir / f"{name}.py").write_text(src, encoding="utf-8")
        cfg = self._load_config()
        cfg.setdefault("sources", {})[name] = url
        cfg["enabled"] = sorted(set(cfg.get("enabled", [])) | {name})
        self._save_config(cfg)
        self.load()
        return name

    def remove(self, name: str):
        """Disable, and delete the file only if we fetched it from a URL —
        hand-authored local plugins are left on disk."""
        cfg = self._load_config()
        was_fetched = name in cfg.get("sources", {})
        cfg["enabled"] = [x for x in cfg.get("enabled", []) if x != name]
        cfg.get("sources", {}).pop(name, None)
        self._save_config(cfg)
        if was_fetched:
            (self.dir / f"{name}.py").unlink(missing_ok=True)
        self.load()
