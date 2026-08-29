"""
agent_memory.py
Minimal harness: Qwen (via Ollama) as the reasoning "brain", backed by two stores —
the ./memory/*.md convention files (context) and agentmemory_db in Postgres (episodic log).

Not a framework — just enough wiring to test that the pieces work together:
  1. load_markdown_memory()  -> reads ./memory/*.md as system context
  2. ask_qwen(prompt)        -> sends context + prompt to Qwen via Ollama
  3. remember() / recall()   -> logs each exchange to agentmemory_db
"""

import hashlib
import json
import os
import re
import shlex
import time
from queue import Queue
from threading import Lock, Semaphore, Thread
from pathlib import Path

import psycopg2
import requests
from dotenv import load_dotenv

from plugin_hub import PluginHub

load_dotenv()

# Plugin layer. Plugins live in ./plugins/*.py and hook into slash commands,
# system context, lifecycle events, model adapters, and UI panels. Loaded at
# the bottom of this module (after everything it might use is defined).
HUB = PluginHub(Path(__file__).parent / "plugins")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# Optional second Ollama instance for ":cloud" models. The primary host runs the
# IPEX-LLM build (fast local iGPU inference, Ollama 0.9.3) which can't proxy cloud
# models; a stock Ollama on OLLAMA_CLOUD_HOST handles those. Empty = no routing.
OLLAMA_CLOUD_HOST = os.getenv("OLLAMA_CLOUD_HOST", "")

# OpenRouter (openai-compatible aggregator). Models named "openrouter/<slug>" are
# sent here instead of Ollama. Set OPENROUTER_API_KEY to enable; OPENROUTER_MODELS
# is the comma-separated shortlist shown in the model picker.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE = os.getenv("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
OPENROUTER_MODELS = [
    m.strip() for m in os.getenv(
        "OPENROUTER_MODELS",
        "openai/gpt-oss-120b,z-ai/glm-5.2,moonshotai/kimi-k3,"
        "moonshotai/kimi-k2.5,qwen/qwen3-vl-235b-a22b-instruct",
    ).split(",") if m.strip()
]
# Soft monthly ceiling for OpenRouter spend (USD). 0 disables the warning.
OPENROUTER_MONTHLY_BUDGET = float(os.getenv("OPENROUTER_MONTHLY_BUDGET", "0") or 0)
# $ per 1M tokens (input, output) — fallback when OpenRouter doesn't report cost.
_OPENROUTER_PRICES = {
    "openai/gpt-oss-120b": (0.03, 0.17),
    "z-ai/glm-5.2": (0.42, 1.32),
    "moonshotai/kimi-k3": (2.55, 12.75),
    "moonshotai/kimi-k2.5": (0.45, 2.25),
    "qwen/qwen3-vl-235b-a22b-instruct": (0.20, 0.88),
}
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))

# /research orchestration. The orchestrator (decompose + synthesize) should be a
# capable model; subagents are chosen per-subtask by the orchestrator.
RESEARCH_ORCHESTRATOR_MODEL = os.getenv(
    "RESEARCH_ORCHESTRATOR_MODEL",
    "openrouter/openai/gpt-oss-120b" if OPENROUTER_API_KEY else "gpt-oss:120b-cloud",
)
RESEARCH_MAX_SUBTASKS = int(os.getenv("RESEARCH_MAX_SUBTASKS", "5"))
RESEARCH_SUBTASK_TIMEOUT = int(os.getenv("RESEARCH_SUBTASK_TIMEOUT", "200"))
RESEARCH_MAX_PARALLEL = int(os.getenv("RESEARCH_MAX_PARALLEL", "4"))
# v3: a subagent may split its question further, up to this depth (1 = the root
# subtasks only, no recursion). RESEARCH_MAX_NODES caps total agents per run.
RESEARCH_MAX_DEPTH = int(os.getenv("RESEARCH_MAX_DEPTH", "2"))
RESEARCH_MAX_NODES = int(os.getenv("RESEARCH_MAX_NODES", "24"))
RESEARCH_DEDUP = os.getenv("RESEARCH_DEDUP", "1") != "0"
DATABASE_URL = os.getenv("DATABASE_URL")
MEMORY_DIR = Path(__file__).parent / "memory"
IMAGES_DIR = Path(__file__).parent / "webapp" / "images"
# Root under which project working folders are created and browsed.
PROJECTS_ROOT = Path(
    os.getenv("PROJECTS_ROOT", str(Path.home() / "ai-projects"))
).expanduser()

ARCHITECTURE_NOTE = """--- runtime architecture (not a memory/ file, describes this system itself) ---
In addition to the markdown files below, this memory system persists every
conversation turn (role, content, timestamp) to a PostgreSQL database:
  - Database: agentmemory_db (PostgreSQL 17, local)
  - Table: memory_entries (id, role, content, created_at)
Prior turns from that table are injected into this conversation as chat
history on every request, giving cross-session recall beyond the markdown
files. When asked what backs this memory system, mention both: the markdown
files for conventions/policy, and agentmemory_db for episodic conversation
history."""


def load_markdown_memory(memory_dir: Path = MEMORY_DIR) -> str:
    """Concatenates all .md files under memory_dir into one context blob."""
    parts = []
    for file_path in sorted(memory_dir.rglob("*.md")):
        relative = file_path.relative_to(memory_dir)
        parts.append(f"--- {relative} ---\n{file_path.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def is_cloud_model(name: str | None) -> bool:
    """True for Ollama cloud models, whose tag is 'cloud' or ends '-cloud'
    (e.g. 'kimi-k3:cloud', 'gpt-oss:120b-cloud')."""
    tag = (name or "").rsplit(":", 1)[-1]
    return tag == "cloud" or tag.endswith("-cloud")


def _host_for_model(model: str | None, has_image: bool = False) -> str:
    """Routes to OLLAMA_CLOUD_HOST (a modern stock Ollama) for ':cloud' models
    AND for any image request — the primary host runs the IPEX-LLM build whose
    llama.cpp is too old for newer vision architectures (e.g. qwen3vl). Plain
    text goes to the fast primary OLLAMA_HOST."""
    name = model or OLLAMA_MODEL
    if OLLAMA_CLOUD_HOST and (is_cloud_model(name) or has_image):
        return OLLAMA_CLOUD_HOST
    return OLLAMA_HOST


# --- OpenRouter (openai-compatible) ----------------------------------------

def is_openrouter_model(name: str | None) -> bool:
    return bool(name) and name.startswith("openrouter/")


def _openrouter_slug(name: str) -> str:
    return name.split("openrouter/", 1)[1]


def _openrouter_headers() -> dict:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set — cannot use openrouter/* models")
    return {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "X-Title": "ROD.AI harness",
    }


def _openrouter_messages(context, history, prompt, image_b64=None):
    msgs = []
    if context:
        msgs.append({"role": "system", "content": context})
    if history:
        msgs.extend(history)
    if image_b64:
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]})
    else:
        msgs.append({"role": "user", "content": prompt})
    return msgs


def _estimate_cost(model, prompt_tokens, completion_tokens, reported=None):
    """USD for one call. Prefer the provider's reported cost; else a price-table
    estimate for OpenRouter models; local/:cloud Ollama are $0."""
    if reported is not None:
        try:
            return round(float(reported), 6)
        except (TypeError, ValueError):
            pass
    if not is_openrouter_model(model):
        return 0.0
    price = _OPENROUTER_PRICES.get(_openrouter_slug(model))
    if not price or prompt_tokens is None:
        return None
    return round((prompt_tokens * price[0] + (completion_tokens or 0) * price[1]) / 1e6, 6)


def _log_call(model, kind, ms, prompt_tokens=None, completion_tokens=None,
              reported_cost=None, ok=True, error=None):
    """One row in request_log. Must never raise into the caller."""
    try:
        model = model or OLLAMA_MODEL
        cost = _estimate_cost(model, prompt_tokens, completion_tokens, reported_cost)
        tps = (round(completion_tokens / (ms / 1000.0), 1)
               if completion_tokens and ms else None)
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO request_log (model, backend, kind, prompt_tokens, "
                "completion_tokens, ms, tok_per_s, cost_usd, ok, error) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (model, _backend_of(model), kind, prompt_tokens, completion_tokens,
                 int(ms) if ms else None, tps, cost, ok, (str(error)[:500] if error else None)))
            conn.commit()
    except Exception:
        pass


def _openrouter_chat(messages, model, timeout, response_format=None, kind="chat"):
    body = {"model": _openrouter_slug(model), "messages": messages, "stream": False,
            "usage": {"include": True}}
    if response_format:
        body["response_format"] = response_format
    t0 = time.time()
    try:
        resp = requests.post(f"{OPENROUTER_BASE}/chat/completions", json=body,
                             headers=_openrouter_headers(), timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        u = data.get("usage") or {}
        _log_call(model, kind, (time.time() - t0) * 1000,
                  u.get("prompt_tokens"), u.get("completion_tokens"), u.get("cost"))
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        _log_call(model, kind, (time.time() - t0) * 1000, ok=False, error=e)
        raise


def _openrouter_stream(messages, model, timeout, kind="chat"):
    """Yields the same event dicts as ask_qwen_stream(): chunk / done."""
    body = {"model": _openrouter_slug(model), "messages": messages, "stream": True,
            "stream_options": {"include_usage": True}, "usage": {"include": True}}
    t0 = time.time()
    try:
        resp = requests.post(f"{OPENROUTER_BASE}/chat/completions", json=body,
                             headers=_openrouter_headers(), timeout=timeout, stream=True)
        resp.raise_for_status()
    except Exception as e:
        _log_call(model, kind, (time.time() - t0) * 1000, ok=False, error=e)
        raise
    parts, usage = [], {}
    try:
        for line in resp.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8") if isinstance(line, bytes) else line
            if line.startswith(":"):          # OpenRouter keep-alive comment
                continue
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                text = (choice.get("delta") or {}).get("content") or ""
                if text:
                    parts.append(text)
                    yield {"type": "chunk", "text": text}
        _log_call(model, kind, (time.time() - t0) * 1000,
                  usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("cost"))
        yield {
            "type": "done",
            "reply": "".join(parts),
            "eval_count": usage.get("completion_tokens"),
            "eval_duration": None,
            "total_duration": None,
        }
    finally:
        resp.close()


def ask_qwen(prompt: str, context: str = "", history: list | None = None,
             model: str | None = None, timeout: int = OLLAMA_TIMEOUT, kind: str = "chat") -> str:
    """Sends a chat request to Qwen via the Ollama /api/chat endpoint.

    `history` is a list of {"role": "user"|"assistant", "content": str} turns,
    inserted between the system context and the new prompt so Qwen sees prior
    exchanges, not just the file-based memory. `kind` tags the request_log row.
    """
    name = model or OLLAMA_MODEL
    _adapter = HUB.adapter_for(name)
    if _adapter is not None:
        t0 = time.time()
        try:
            out = _adapter.chat(_openrouter_messages(context, history, prompt), name, timeout)
            _log_call(name, kind, (time.time() - t0) * 1000)
            return out
        except Exception as e:
            _log_call(name, kind, (time.time() - t0) * 1000, ok=False, error=e)
            raise
    if is_openrouter_model(name):
        return _openrouter_chat(_openrouter_messages(context, history, prompt), name, timeout, kind=kind)

    messages = []
    if context:
        messages.append({"role": "system", "content": context})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    t0 = time.time()
    try:
        resp = requests.post(
            f"{_host_for_model(model)}/api/chat",
            json={"model": name, "messages": messages, "stream": False},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        _log_call(name, kind, (time.time() - t0) * 1000,
                  data.get("prompt_eval_count"), data.get("eval_count"))
        return data["message"]["content"]
    except Exception as e:
        _log_call(name, kind, (time.time() - t0) * 1000, ok=False, error=e)
        raise


def ask_qwen_stream(prompt: str, context: str = "", history: list | None = None,
                     model: str | None = None, timeout: int = OLLAMA_TIMEOUT,
                     image_b64: str | None = None, kind: str = "chat"):
    """Streaming counterpart to ask_qwen(). Yields dicts:
      {"type": "chunk", "text": str}                          -- one text delta
      {"type": "done", "eval_count", "eval_duration",
                "total_duration", "reply": full text}          -- final summary

    If `image_b64` is given, it's attached to the user message (base64, no
    data: prefix) for a vision-capable model. `model` should be a
    vision-capable model in that case — plain Qwen has no vision capability.
    """
    name = model or OLLAMA_MODEL
    _adapter = HUB.adapter_for(name)
    if _adapter is not None and hasattr(_adapter, "stream"):
        t0 = time.time()
        try:
            for ev in _adapter.stream(_openrouter_messages(context, history, prompt, image_b64),
                                      name, timeout):
                yield ev
        finally:
            _log_call(name, kind, (time.time() - t0) * 1000)
        return
    if is_openrouter_model(name):
        yield from _openrouter_stream(
            _openrouter_messages(context, history, prompt, image_b64), name, timeout, kind=kind)
        return

    messages = []
    if context:
        messages.append({"role": "system", "content": context})
    if history:
        messages.extend(history)
    user_msg = {"role": "user", "content": prompt}
    if image_b64:
        user_msg["images"] = [image_b64]
    messages.append(user_msg)

    t0 = time.time()
    try:
        resp = requests.post(
            f"{_host_for_model(model, has_image=bool(image_b64))}/api/chat",
            json={"model": name, "messages": messages, "stream": True},
            timeout=timeout,
            stream=True,
        )
        resp.raise_for_status()
    except Exception as e:
        _log_call(name, kind, (time.time() - t0) * 1000, ok=False, error=e)
        raise

    # try/finally, not just a plain loop: if the caller stops iterating early
    # (client disconnected / user hit Stop), Python raises GeneratorExit here
    # when this generator is closed. Without an explicit resp.close(), the
    # TCP connection to Ollama -- and the generation running behind it --
    # would keep going indefinitely, wasting GPU compute for a reply nobody
    # will see.
    try:
        full_text = []
        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if data.get("done"):
                _log_call(name, kind, (time.time() - t0) * 1000,
                          data.get("prompt_eval_count"), data.get("eval_count"))
                yield {
                    "type": "done",
                    "reply": "".join(full_text),
                    "eval_count": data.get("eval_count"),
                    "eval_duration": data.get("eval_duration"),
                    "total_duration": data.get("total_duration"),
                }
            else:
                text = data.get("message", {}).get("content", "")
                if text:
                    full_text.append(text)
                    yield {"type": "chunk", "text": text}
    finally:
        resp.close()


def _hosts() -> list[str]:
    """Every distinct Ollama host to query for model discovery (primary first)."""
    hosts = [OLLAMA_HOST]
    if OLLAMA_CLOUD_HOST and OLLAMA_CLOUD_HOST not in hosts:
        hosts.append(OLLAMA_CLOUD_HOST)
    return hosts


def list_models() -> list[str]:
    """Returns model names available across all configured Ollama hosts."""
    return [m["name"] for m in list_models_detailed()]


def list_models_detailed() -> list[dict]:
    """Returns [{"name": ..., "capabilities": [...]}] for each model across all
    configured hosts, so callers can pick a vision-capable model for image
    messages. Hosts share ~/.ollama/models, so names collide; keep the richest
    capability list seen for each name. Primary host must be reachable; a
    secondary that errors is skipped."""
    merged: dict[str, list] = {}
    for i, host in enumerate(_hosts()):
        try:
            resp = requests.get(f"{host}/api/tags", timeout=8)
            resp.raise_for_status()
        except requests.RequestException:
            if i == 0:
                raise
            continue
        for m in resp.json().get("models", []):
            caps = m.get("capabilities", []) or []
            if m["name"] not in merged or len(caps) > len(merged[m["name"]]):
                merged[m["name"]] = caps
    out = [{"name": n, "capabilities": c} for n, c in merged.items()]
    if OPENROUTER_API_KEY:
        for slug in OPENROUTER_MODELS:
            caps = ["completion"]
            if re.search(r"-vl|vision|gpt-4o|gemini|claude-3|-v\b", slug, re.I):
                caps.append("vision")
            out.append({"name": f"openrouter/{slug}", "capabilities": caps})
    out.extend(HUB.adapter_models())
    return out


def first_vision_model(detailed: list[dict] | None = None) -> str | None:
    """Returns the best available vision-capable model, or None. Prefers a local
    Ollama model (free, reliable), then OpenRouter, then an Ollama :cloud model
    (often needs a paid Ollama plan -> 402), so image messages don't auto-route
    to a model the user can't actually call."""
    detailed = detailed if detailed is not None else list_models_detailed()
    vision = [m["name"] for m in detailed if "vision" in (m.get("capabilities") or [])]
    if not vision:
        return None

    def rank(name: str) -> int:
        if is_openrouter_model(name):
            return 0 if OPENROUTER_API_KEY else 3   # fast + reliable when a key is set
        if is_cloud_model(name):
            return 2                                # Ollama :cloud — may need a paid plan
        return 1                                    # local Ollama (works but CPU-slow here)

    return min(vision, key=rank)


def get_connection():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg2.connect(DATABASE_URL)


def ensure_schema():
    """Creates the memory_entries table if it doesn't already exist, and adds
    later columns (image_path, working_dir) if missing on pre-existing tables."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_entries (
                id SERIAL PRIMARY KEY,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                image_path TEXT,
                working_dir TEXT
            )
            """
        )
        cur.execute("ALTER TABLE memory_entries ADD COLUMN IF NOT EXISTS image_path TEXT")
        cur.execute("ALTER TABLE memory_entries ADD COLUMN IF NOT EXISTS working_dir TEXT")
        cur.execute("ALTER TABLE memory_entries ADD COLUMN IF NOT EXISTS model TEXT")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS research_runs (
                id SERIAL PRIMARY KEY,
                question TEXT NOT NULL,
                orchestrator_model TEXT,
                plan TEXT,
                report TEXT,
                status TEXT NOT NULL DEFAULT 'running',
                working_dir TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS research_tasks (
                id SERIAL PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                question TEXT NOT NULL,
                model TEXT NOT NULL,
                note TEXT,
                status TEXT NOT NULL DEFAULT 'running',
                ms INTEGER,
                depth INTEGER NOT NULL DEFAULT 1,
                path TEXT
            )
            """
        )
        cur.execute("ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS depth INTEGER NOT NULL DEFAULT 1")
        cur.execute("ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS path TEXT")
        cur.execute("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS findings_raw INTEGER")
        cur.execute("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS findings_distinct INTEGER")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS request_log (
                id SERIAL PRIMARY KEY,
                ts TIMESTAMPTZ NOT NULL DEFAULT now(),
                model TEXT NOT NULL,
                backend TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'chat',
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                ms INTEGER,
                tok_per_s REAL,
                cost_usd DOUBLE PRECISION,
                ok BOOLEAN NOT NULL DEFAULT true,
                error TEXT
            )
            """
        )
        conn.commit()


# Every SELECT that feeds a row tuple to callers uses this column order, so the
# positional indices ([0]=id .. [5]=working_dir, [6]=model) stay consistent everywhere.
_ROW_COLS = "id, role, content, created_at, image_path, working_dir, model"


def remember(role: str, content: str, image_path: str | None = None,
             working_dir: str | None = None, model: str | None = None) -> int:
    """Logs one exchange turn (role: 'user' or 'assistant') and returns its id.
    `model` is the model that produced an assistant turn."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO memory_entries (role, content, image_path, working_dir, model) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (role, content, image_path, working_dir, model),
        )
        entry_id = cur.fetchone()[0]
        conn.commit()
        return entry_id


def recall(limit: int = 10):
    """Returns the most recent `limit` entries, oldest first."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT {_ROW_COLS} FROM memory_entries ORDER BY id DESC LIMIT %s",
            (limit,),
        )
        rows = cur.fetchall()
    return list(reversed(rows))


def recall_prompts(limit: int = 20):
    """Returns the most recent `limit` user-role entries, oldest first.

    Unlike recall(), this filters by role in SQL rather than by row count,
    so limit=20 actually means 20 prompts, not 20 rows split across
    user/assistant turns.
    """
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT {_ROW_COLS} FROM memory_entries "
            "WHERE role = 'user' ORDER BY id DESC LIMIT %s",
            (limit,),
        )
        rows = cur.fetchall()
    return list(reversed(rows))


def get_turn(user_entry_id: int):
    """Returns the user row at `user_entry_id` plus its paired assistant reply
    (the next row by id, since query_memory_system() writes user then
    assistant back to back). Returns a list of 1 or 2 rows."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT {_ROW_COLS} FROM memory_entries "
            "WHERE id >= %s ORDER BY id ASC LIMIT 2",
            (user_entry_id,),
        )
        return cur.fetchall()


# --- project working folders -------------------------------------------------

# Starter files written when a new project folder is created. Deliberately
# minimal -- enough to open in an editor and run, not a full framework layout.
PROJECT_SCAFFOLDS: dict[str, dict[str, str]] = {
    "flask": {
        "app.py": (
            "from flask import Flask\n\n"
            "app = Flask(__name__)\n\n\n"
            "@app.route(\"/\")\n"
            "def index():\n"
            "    return \"Hello from Flask\"\n\n\n"
            "if __name__ == \"__main__\":\n"
            "    app.run(host=\"127.0.0.1\", port=5000, debug=True)\n"
        ),
        "requirements.txt": "flask\n",
        "templates/.gitkeep": "",
        "static/.gitkeep": "",
        ".gitignore": "__pycache__/\n*.pyc\n.venv/\n",
        "README.md": "# {name}\n\nFlask app.\n\n    python -m venv .venv\n"
                     "    .venv\\Scripts\\pip install -r requirements.txt\n"
                     "    .venv\\Scripts\\python app.py\n",
    },
    "nodejs": {
        "package.json": (
            "{\n"
            "  \"name\": \"{slug}\",\n"
            "  \"version\": \"0.1.0\",\n"
            "  \"private\": true,\n"
            "  \"main\": \"index.js\",\n"
            "  \"scripts\": { \"start\": \"node index.js\" }\n"
            "}\n"
        ),
        "index.js": "console.log(\"Hello from Node.js\");\n",
        ".gitignore": "node_modules/\nnpm-debug.log*\n",
        "README.md": "# {name}\n\nNode.js app.\n\n    npm install\n    npm start\n",
    },
    "python": {
        "main.py": "def main():\n    print(\"Hello from Python\")\n\n\n"
                   "if __name__ == \"__main__\":\n    main()\n",
        "requirements.txt": "",
        ".gitignore": "__pycache__/\n*.pyc\n.venv/\n",
        "README.md": "# {name}\n\nPython app.\n\n    python -m venv .venv\n"
                     "    .venv\\Scripts\\python main.py\n",
    },
    "c": {
        "main.c": (
            "#include <stdio.h>\n\n"
            "int main(void) {\n"
            "    printf(\"Hello from C\\n\");\n"
            "    return 0;\n"
            "}\n"
        ),
        "Makefile": (
            "CC = gcc\n"
            "CFLAGS = -Wall -Wextra -O2\n\n"
            "{slug}: main.c\n"
            "\t$(CC) $(CFLAGS) -o {slug} main.c\n\n"
            "clean:\n"
            "\trm -f {slug}\n"
        ),
        ".gitignore": "*.o\n*.exe\n",
        "README.md": "# {name}\n\nC app.\n\n    make\n    ./{slug}\n",
    },
}
PROJECT_KINDS = tuple(PROJECT_SCAFFOLDS)


def _slugify(name: str) -> str:
    keep = [c.lower() if c.isalnum() else "-" for c in name.strip()]
    slug = "".join(keep).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "project"


def _safe_project_path(rel: str = "") -> Path:
    """Resolves `rel` under PROJECTS_ROOT, rejecting anything that escapes it
    (via .., absolute paths, symlinks)."""
    root = PROJECTS_ROOT.resolve()
    target = (root / (rel or "")).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"path escapes projects root: {rel!r}")
    return target


def list_projects(rel: str = "") -> dict:
    """Lists immediate subdirectories of PROJECTS_ROOT/rel for the folder
    browser. Creates PROJECTS_ROOT on first use."""
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    here = _safe_project_path(rel)
    here.mkdir(parents=True, exist_ok=True)
    dirs = sorted(
        (p.name for p in here.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=str.lower,
    )
    rel_norm = here.relative_to(PROJECTS_ROOT.resolve()).as_posix()
    rel_norm = "" if rel_norm == "." else rel_norm
    parent = None
    if rel_norm:
        p = Path(rel_norm).parent.as_posix()
        parent = "" if p == "." else p
    return {
        "root": str(PROJECTS_ROOT.resolve()),
        "rel": rel_norm,
        "abs": str(here),
        "parent": parent,
        "dirs": dirs,
    }


# Records which files create_project wrote and their original hashes, so /build
# can tell an untouched starter stub (safe to overwrite) from real user content.
SCAFFOLD_MANIFEST = ".rodai-scaffold.json"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_project(name: str, kind: str, parent_rel: str = "") -> dict:
    """Creates a project folder under PROJECTS_ROOT/parent_rel and writes the
    starter files for `kind` (one of PROJECT_KINDS). Returns its abs/rel path."""
    if kind not in PROJECT_SCAFFOLDS:
        raise ValueError(f"unknown project kind: {kind!r} (expected one of {PROJECT_KINDS})")
    folder = _slugify(name)
    target = _safe_project_path((Path(parent_rel) / folder).as_posix())
    if target.exists():
        raise FileExistsError(f"folder already exists: {target}")
    target.mkdir(parents=True)
    written, hashes = [], {}
    for relpath, template in PROJECT_SCAFFOLDS[kind].items():
        body = template.replace("{name}", name.strip()).replace("{slug}", folder)
        dest = target / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        written.append(relpath)
        hashes[relpath] = _sha256(dest.read_bytes())
    (target / SCAFFOLD_MANIFEST).write_text(
        json.dumps({"kind": kind, "files": hashes}, indent=2), encoding="utf-8")
    rel = target.relative_to(PROJECTS_ROOT.resolve()).as_posix()
    return {"rel": rel, "abs": str(target), "kind": kind, "files": written}


def _pristine_scaffold_files(base: Path) -> set[str]:
    """Returns the set of scaffold-written files in `base` that are still
    byte-identical to what create_project wrote (i.e. untouched boilerplate)."""
    manifest = base / SCAFFOLD_MANIFEST
    if not manifest.exists():
        return set()
    try:
        recorded = json.loads(manifest.read_text(encoding="utf-8")).get("files", {})
    except (ValueError, OSError):
        return set()
    pristine = set()
    for relpath, want in recorded.items():
        f = base / relpath
        if f.is_file() and _sha256(f.read_bytes()) == want:
            pristine.add(Path(relpath).as_posix())
    return pristine


# --- conversation plumbing --------------------------------------------------

def _identity_note(model: str | None) -> str:
    name = model or OLLAMA_MODEL
    kind = ("OpenRouter" if is_openrouter_model(name)
            else "Ollama Cloud" if is_cloud_model(name) else "a local Ollama model")
    return (
        f"\n\n--- runtime identity ---\nYou are being served as \"{name}\" ({kind}) "
        f"through the ROD.AI harness. You are NOT Claude, GPT, Gemini, or any hosted "
        f"assistant. If asked which model you are or what processed this prompt, "
        f"answer exactly: {name}."
    )


def _build_context_and_history(history_limit: int = 10, working_dir: str | None = None,
                               model: str | None = None):
    """Shared setup for both query_memory_system() and its streaming twin:
    ensures the schema exists, builds the system context, and recalls prior
    turns as chat history. Names the working folder and the current model so the
    assistant can answer questions about its own context accurately."""
    ensure_schema()
    context = (ARCHITECTURE_NOTE + "\n\n" + load_markdown_memory() + _identity_note(model)
               + HUB.context_note(model, working_dir))
    if working_dir:
        context += (
            f"\n\n--- working folder ---\nThis conversation's project working "
            f"folder is: {working_dir}\nWhen the user refers to \"the project\", "
            f"\"this folder\", or asks for files/paths, assume that directory."
        )
    prior_rows = recall(limit=history_limit)
    history = [
        {"role": row[1], "content": row[2]}
        for row in prior_rows
        if row[1] in ("user", "assistant")
    ]
    return context, history


def query_memory_system(user_prompt: str, history_limit: int = 10, model: str | None = None,
                         timeout: int = OLLAMA_TIMEOUT, working_dir: str | None = None) -> str:
    """End-to-end: load file memory as context, recall prior turns from
    agentmemory_db, ask Qwen, then log this turn for future recall."""
    context, history = _build_context_and_history(history_limit, working_dir, model)
    remember("user", user_prompt, working_dir=working_dir)
    answer = ask_qwen(user_prompt, context=context, history=history, model=model, timeout=timeout)
    remember("assistant", answer, working_dir=working_dir, model=model or OLLAMA_MODEL)
    return answer


def query_memory_system_stream(user_prompt: str, history_limit: int = 10, model: str | None = None,
                                timeout: int = OLLAMA_TIMEOUT, image_b64: str | None = None,
                                image_path: str | None = None, working_dir: str | None = None):
    """Streaming counterpart to query_memory_system(). Yields the same event
    dicts as ask_qwen_stream(); logs the user turn immediately (with
    image_path if an image was attached) and the assistant turn once the
    "done" event arrives with the full text."""
    context, history = _build_context_and_history(history_limit, working_dir, model)
    remember("user", user_prompt, image_path=image_path, working_dir=working_dir)
    used_model = model or OLLAMA_MODEL
    reply_logged = False
    try:
        for event in ask_qwen_stream(user_prompt, context=context, history=history,
                                      model=model, timeout=timeout, image_b64=image_b64,
                                      kind="vision" if image_b64 else "chat"):
            if event["type"] == "done":
                remember("assistant", event["reply"], working_dir=working_dir, model=used_model)
                reply_logged = True
                event.setdefault("model", used_model)
                HUB.emit("chat.done", {"model": used_model, "prompt": user_prompt,
                                       "reply": event["reply"], "working_dir": working_dir,
                                       "tokens": event.get("eval_count")})
            yield event
    finally:
        # If the stream was cut short (client hit Stop / disconnected) before
        # a "done" event, the user turn above would otherwise have no paired
        # assistant row -- get_turn() assumes "next row by id" is always the
        # reply, so an unpaired user row would incorrectly latch onto
        # whatever unrelated message comes next. Log a placeholder instead.
        if not reply_logged:
            remember("assistant", "[interrupted]", working_dir=working_dir, model=used_model)


# --- setup.bat / setup.sh generation ---------------------------------------

# Ordered (regex, human description) pairs used to label each step with a
# "rem N. <description>" comment in the generated scripts.
_STEP_DESCRIPTIONS = [
    (r"python3?\s+-m\s+venv\b", "Create a virtual environment"),
    (r"(?:source|call|\.)\s+\S*activate", "Activate the virtual environment"),
    (r"pip3?\s+install\s+-r\b", "Install required Python packages"),
    (r"pip3?\s+install\b", "Install Python packages"),
    (r"(?:npm|pnpm)\s+(?:install|ci)\b|^yarn\b", "Install Node dependencies"),
    (r"(?:cp|copy)\s+\S*\.env", "Copy the example environment file"),
    (r"(?:cp|copy)\b", "Copy files"),
    (r"createdb\b", "Create the PostgreSQL database"),
    (r"(?:flask\s+db|alembic)\s+upgrade", "Apply database migrations"),
    (r"psql\b.*\s-f\b", "Initialise the database schema"),
    (r"psql\b", "Run a database command"),
    (r"flask\s+(?:run|--app)\b", "Run the Flask development server"),
    (r"python3?\s+\S*(?:app|run|main|manage|wsgi)\.py", "Run the application"),
    (r"(?:npm|pnpm|yarn)\s+(?:run\s+)?(?:dev|start)", "Start the development server"),
    (r"uvicorn\b|gunicorn\b", "Start the application server"),
    (r"docker(?:\s+compose|-compose)\s+up", "Start services with Docker"),
    (r"make\b", "Build the project"),
    (r"mkdir\b", "Create a directory"),
    (r"npx\s+prisma\b", "Set up the database with Prisma"),
    (r"\b(open|start|xdg-open)\s+https?://", "Open the API docs in a browser"),
]


def _describe_step(cmd: str) -> str:
    for pat, desc in _STEP_DESCRIPTIONS:
        if re.search(pat, cmd):
            return desc
    return "Run: " + cmd


def _split_inline_comment(step: str) -> tuple[str, str]:
    """'createdb fleetdb   # adjust name' -> ('createdb fleetdb', 'adjust name')."""
    m = re.match(r"^(.*?\S)\s+#\s*(.+?)\s*$", step)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return step.strip(), ""


def _to_backslashes(token: str) -> str:
    if token.startswith("-") or "://" in token or "/" not in token:
        return token
    return token.replace("/", "\\")


def _translate_step_to_bat(cmd: str) -> str:
    """Best-effort POSIX-ish shell command -> Windows batch. Unknown commands
    pass through unchanged."""
    s = cmd.strip().lstrip("$>").strip()
    m = re.match(r"^(?:source|\.)\s+(\S+)/bin/activate\s*$", s)
    if m:
        return ("call " + m.group(1) + "/Scripts/activate.bat").replace("/", "\\")
    if "&&" in s:
        return "\r\n".join(_translate_step_to_bat(p) for p in s.split("&&"))
    # posix=False keeps Windows backslash paths intact (source/activate is already
    # handled above; other steps rarely contain quotes).
    try:
        parts = shlex.split(s, posix=False)
    except ValueError:
        parts = s.split()
    if not parts:
        return s
    head, rest = parts[0], parts[1:]
    # idempotency: don't recreate a venv, tolerate an existing database
    if head in ("python", "python3") and rest[:2] == ["-m", "venv"] and len(rest) >= 3:
        d = _to_backslashes(rest[2])
        return f"if not exist {d}\\Scripts\\python.exe {head} -m venv {rest[2]}"
    if head == "createdb" and rest:
        db = rest[-1]
        return f'createdb {" ".join(rest)} 2>nul || echo   (database "{db}" already exists)'
    if head in ("open", "xdg-open") and rest:
        return f'start "" {rest[0]}'
    if head == "rm":
        recursive = any(a in ("-r", "-rf", "-fr", "-R", "-Rf") for a in rest)
        targets = [_to_backslashes(a) for a in rest if not a.startswith("-")]
        return ("rmdir /s /q " if recursive else "del /q ") + " ".join(targets)
    if head == "mkdir":
        targets = [_to_backslashes(a) for a in rest if not a.startswith("-")]
        return " & ".join(f"if not exist {t} mkdir {t}" for t in targets)
    if head == "export":
        return "set " + " ".join(rest)
    if head == "touch":
        return " & ".join(f"type nul > {_to_backslashes(a)}" for a in rest if not a.startswith("-"))
    alias = {"cp": "copy", "mv": "move", "cat": "type", "ls": "dir",
             "python3": "python", "pip3": "pip", "clear": "cls", "which": "where"}
    head = alias.get(head, head)
    if head in ("copy", "move", "type", "del"):
        rest = [_to_backslashes(a) for a in rest]
    return " ".join([head, *rest])


def _translate_step_to_sh(cmd: str) -> str:
    """Light touch for setup.sh: commands are already POSIX; just add the same
    idempotency guards as the batch side."""
    s = cmd.lstrip("$>").strip()
    m = re.match(r"(python3?)\s+-m\s+venv\s+(\S+)\s*$", s)
    if m:
        return f"[ -x {m.group(2)}/bin/python ] || {m.group(1)} -m venv {m.group(2)}"
    m = re.match(r"createdb\s+(.+?)\s*$", s)
    if m:
        return f"createdb {m.group(1)} 2>/dev/null || echo \"  (database '{m.group(1).split()[-1]}' already exists)\""
    return s


def _pretty_app_title(app_name: str) -> str:
    name = re.sub(r"[-_]+", " ", (app_name or "").strip()).strip()
    if not name:
        return "the application"
    if re.search(r"\b(app|application|api|service|site|server)$", name, re.I):
        return f"the {name.title()}"
    return f"the {name.title()} app"


_SERVER_RUN = re.compile(
    r"^\s*(python3?\s+\S+\.py|flask\s+run|(?:npm|pnpm|yarn)\s+(?:run\s+)?(?:dev|start)"
    r"|uvicorn\b|gunicorn\b|node\s+\S+)\b")


def _clean_steps(steps: list[str]) -> list[tuple[str, str]]:
    out = []
    for raw in steps:
        cmd, comment = _split_inline_comment(str(raw))
        if cmd:
            out.append((cmd, comment))
    return out


def steps_to_bat(steps: list[str], app_name: str = "", preamble: list[str] | None = None) -> str:
    bar = "rem " + "-" * 49
    out = ["@echo off", bar, f"rem Setup script for {_pretty_app_title(app_name)}", bar, ""]
    if preamble:
        out.append("rem 0. Environment (PostgreSQL connection, tool paths)")
        out += list(preamble)
        out.append("")
    pairs = _clean_steps(steps)
    for i, (cmd, comment) in enumerate(pairs):
        desc = _describe_step(cmd) + (f" ({comment})" if comment else "")
        out.append(f"rem {i + 1}. {desc}")
        # A server that isn't the final step (e.g. followed by "open .../docs")
        # must run in its own window so the script continues.
        if _SERVER_RUN.match(cmd) and i < len(pairs) - 1:
            out.append(f'start "{_pretty_app_title(app_name)}" cmd /k {_translate_step_to_bat(cmd)}')
            out.append("ping -n 4 127.0.0.1 >nul")
        else:
            out.append(_translate_step_to_bat(cmd))
        out.append("")
    out += [bar, "rem End of setup", bar, ""]
    return "\r\n".join(out)


def steps_to_sh(steps: list[str], app_name: str = "", preamble: list[str] | None = None) -> str:
    out = ["#!/usr/bin/env bash", "set -e", "", f"# Setup script for {_pretty_app_title(app_name)}", ""]
    if preamble:
        out.append("# 0. Environment (PostgreSQL connection, tool paths)")
        out += list(preamble)
        out.append("")
    pairs = _clean_steps(steps)
    for i, (cmd, comment) in enumerate(pairs):
        desc = _describe_step(cmd) + (f" ({comment})" if comment else "")
        out.append(f"# {i + 1}. {desc}")
        if _SERVER_RUN.match(cmd) and i < len(pairs) - 1:
            out.append(_translate_step_to_sh(cmd) + " &")
            out.append("sleep 3")
        else:
            out.append(_translate_step_to_sh(cmd))
        out.append("")
    out += ["# End of setup", ""]
    return "\n".join(out)


def _nonclobber_name(base: Path, name: str) -> str:
    if not (base / name).exists():
        return name
    stem, _, ext = name.partition(".")
    return f"{stem}.generated.{ext}"


def _setup_preambles(pg: dict | None, pg_bin: str | None, steps: list[str]) -> tuple[list[str], list[str]]:
    """(bat_lines, sh_lines) that set PostgreSQL env + tool paths, emitted only
    when the steps actually invoke psql/createdb."""
    needs_pg = any(re.search(r"\b(psql|createdb|dropdb|pg_dump|pg_restore)\b", s) for s in steps)
    if not needs_pg:
        return [], []
    bat, sh = [], []
    if pg:
        for k, v in (("PGUSER", pg["user"]), ("PGPASSWORD", pg["password"]),
                     ("PGHOST", pg["host"]), ("PGPORT", pg["port"])):
            bat.append(f"set {k}={v}")
            sh.append(f'export {k}="{v}"')
    if pg_bin:
        bat.append(f'set PATH={pg_bin};%PATH%')
        # on POSIX, psql/createdb are normally already on PATH
        sh.append(f'export PATH="{pg_bin.replace(chr(92), "/")}:$PATH"')
    return bat, sh


def write_setup_scripts(base: Path, steps: list[str], app_name: str = "",
                        pg: dict | None = None, pg_bin: str | None = None) -> dict:
    """Writes setup.bat + setup.sh into `base`. If setup.bat / setup.sh already
    exist, writes setup.generated.bat / setup.generated.sh instead. When `pg` is
    given and the steps use psql/createdb, prepends the PostgreSQL connection env
    and drops now-redundant '.env' copy steps."""
    clean = [s.strip() for s in (str(x) for x in steps) if s and s.strip()]
    clean = [s for s in clean if not s.lstrip().startswith(("#", "rem ", "//"))]
    if pg:  # build_app_stream already wrote a real .env
        clean = [s for s in clean if not re.match(r"(cp|copy)\s+\.env\.example\s+\.env\s*$", s, re.I)]
    if not clean:
        return {"files": [], "steps": []}
    bat_pre, sh_pre = _setup_preambles(pg, pg_bin, clean)
    written = []
    for name, body in (
        ("setup.bat", steps_to_bat(clean, app_name, bat_pre)),
        ("setup.sh", steps_to_sh(clean, app_name, sh_pre)),
    ):
        fname = _nonclobber_name(base, name)
        (base / fname).write_text(body, encoding="utf-8", newline="")
        written.append(fname)
    return {"files": written, "steps": clean}


def parse_next_steps(report_text: str) -> list[str]:
    """Extracts the command lines under a 'Next steps' heading from a /build
    report (or any markdown with a numbered/bulleted list under that header)."""
    steps, capturing = [], False
    for ln in report_text.splitlines():
        t = ln.strip()
        if re.match(r"^\*{0,2}\s*next steps\s*:?\s*\*{0,2}$", t, re.I):
            capturing = True
            continue
        if not capturing:
            continue
        m = re.match(r"^(?:\d+[.)]|[-*])\s+(.*)$", t)
        if m:
            steps.append(m.group(1).strip().strip("`").strip())
        elif t:
            break
    return steps


def generate_setup_stream(working_dir: str | None, steps_text: str = ""):
    """/setup: (re)generate setup.bat + setup.sh in the working folder. With
    `steps_text`, translate those lines; otherwise reuse the 'Next steps' from
    the most recent /build report for this folder. Yields status/file/done/error."""
    ensure_schema()
    try:
        base = _require_build_dir(working_dir)
    except ValueError as e:
        yield {"type": "error", "error": str(e)}
        return

    remember("user", f"/setup {steps_text}".strip(), working_dir=working_dir)

    steps, source = [], ""
    if steps_text.strip():
        for line in re.split(r"[\r\n;]+", steps_text):
            s = re.sub(r"^\s*(?:\$|>|\d+[.)])\s*", "", line).strip().strip("`").strip()
            if s:
                steps.append(s)
        source = "the steps you provided"
    else:
        for row in reversed(recall(limit=200)):
            if row[1] == "assistant" and (row[5] or "") == working_dir:
                found = parse_next_steps(row[2])
                if found:
                    steps, source = found, "the last /build in this folder"
                    break

    if not steps:
        msg = ("No steps provided, and no recent /build with a \"Next steps\" "
               "section was found for this folder. Paste the steps after /setup.")
        remember("assistant", msg, working_dir=working_dir)
        yield {"type": "error", "error": msg}
        return

    yield {"type": "status", "text": f"Generating setup scripts from {source}…"}
    pg = _local_pg() if (base / ".env").exists() else None
    info = write_setup_scripts(base, steps, base.name, pg=pg, pg_bin=_pg_bin_dir())
    for fn in info["files"]:
        yield {"type": "file", "path": fn, "status": "created"}

    bat = next((f for f in info["files"] if f.endswith(".bat")), "setup.bat")
    sh = next((f for f in info["files"] if f.endswith(".sh")), "setup.sh")
    lines = [f"Wrote setup scripts from {source}:", ""]
    lines += [f"- `{fn}`" for fn in info["files"]]
    lines += ["", f"Run **`{bat}`** (Windows) or **`bash {sh}`** to execute:", ""]
    lines += [f"{i + 1}. `{s}`" for i, s in enumerate(info["steps"])]
    report = "\n".join(lines)
    remember("assistant", report, working_dir=working_dir)
    yield {"type": "done", "reply": report, "created": info["files"]}


# --- /build : scaffold a whole app from a natural-language spec -------------

BUILD_SYSTEM_PROMPT = """You are a senior full-stack engineer. The user describes an
application to build. Respond with ONLY a single JSON object -- no prose, no
markdown fences:

{
  "app_name": "<short kebab-case name>",
  "summary": "<2-4 sentences describing what you generated>",
  "files": [
    {"path": "<relative/path/with/forward-slashes>", "content": "<complete file contents>"}
  ],
  "post_steps": ["<setup or run command>", "..."]
}

Requirements:
- Produce a COMPLETE, runnable project. No TODOs, no "...", no stub function bodies.
- Relative paths only: forward slashes, no leading slash, no "..".
- Always include: dependency manifests (requirements.txt / package.json), a
  PostgreSQL schema .sql file when a database is involved, a .env.example, and a
  README.md with exact run steps.
- requirements.txt / package.json MUST list EVERY imported package, with pinned
  versions (e.g. "Flask==3.0.3"). Do not rely on transitive installs.
- SQL schema files must be idempotent: "CREATE TABLE IF NOT EXISTS ...",
  "CREATE INDEX IF NOT EXISTS ...", etc. so re-running setup is safe.
- Exactly ONE entrypoint (run.py OR app.py, not both). If you use an app-factory
  package, either keep templates/ and static/ INSIDE that package, or pass
  template_folder/static_folder explicitly to Flask().
- Never bind the dev server to port 5000 (reserved on this machine). Use 5001+.
- .env.example must list every environment variable the code reads, with
  placeholder values, including DATABASE_URL when a database is used.
- If the app exposes an HTTP/JSON API, it MUST serve interactive OpenAPI/Swagger
  docs from the app itself, and every endpoint must be documented (tags,
  parameters, request/response schemas):
    * Flask  -> use `flasgger` (add to requirements.txt); Swagger(app) plus a
      YAML spec in each view's docstring; UI at /apidocs/.
    * FastAPI -> the built-in /docs (nothing extra needed).
    * Express -> `swagger-ui-express` + `swagger-jsdoc`; UI at /api-docs.
    * Django REST -> `drf-spectacular`; UI at /api/schema/swagger-ui/.
  State the docs URL in README.md and as the final post_step
  ("open http://localhost:<port>/apidocs/").
- Keep it minimal but functional; prefer a few well-organized files over sprawl.
"""


def _extract_json_object(text: str) -> dict:
    """Pulls the first balanced {...} object out of a model response, tolerating
    markdown fences or stray prose around it."""
    s = text.strip()
    if s.startswith("```"):
        parts = s.split("```")
        if len(parts) >= 2:
            s = parts[1]
            if s.lower().startswith("json"):
                s = s[4:]
    start = s.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in model response ({len(text)} chars)")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start:i + 1])
    raise ValueError(f"unterminated JSON in model response ({len(text)} chars) -- likely truncated")


def _chat_json(model_name: str, system: str, user: str, timeout: int, kind: str = "json") -> dict:
    """One-shot chat constrained to return a JSON object. Handles both the
    Ollama (format:'json') and OpenRouter (response_format) request shapes."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if is_openrouter_model(model_name):
        raw = _openrouter_chat(messages, model_name, timeout,
                               response_format={"type": "json_object"}, kind=kind)
    else:
        t0 = time.time()
        try:
            resp = requests.post(
                f"{_host_for_model(model_name)}/api/chat",
                json={"model": model_name, "messages": messages, "stream": False,
                      "format": "json", "options": {"num_ctx": 8192}},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            _log_call(model_name, kind, (time.time() - t0) * 1000,
                      data.get("prompt_eval_count"), data.get("eval_count"))
            raw = data["message"]["content"]
        except Exception as e:
            _log_call(model_name, kind, (time.time() - t0) * 1000, ok=False, error=e)
            raise
    return _extract_json_object(raw)


def _require_build_dir(working_dir: str | None) -> Path:
    if not working_dir:
        raise ValueError("no working folder selected -- pick or create one first (the folder chip)")
    base = Path(working_dir).expanduser().resolve()
    root = PROJECTS_ROOT.resolve()
    if base != root and root not in base.parents:
        raise ValueError(f"working folder must be under {root}")
    if not base.is_dir():
        raise ValueError(f"working folder does not exist: {base}")
    return base


def _local_pg() -> dict | None:
    """Parses the harness DATABASE_URL into connection parts so generated apps
    can reuse this machine's PostgreSQL. Returns None if DATABASE_URL is unset."""
    if not DATABASE_URL:
        return None
    from urllib.parse import urlsplit, unquote
    u = urlsplit(DATABASE_URL)
    if not u.hostname:
        return None
    return {
        "user": unquote(u.username or "postgres"),
        "password": unquote(u.password or ""),
        "host": u.hostname,
        "port": str(u.port or 5432),
    }


def _pg_bin_dir() -> str | None:
    """Directory holding psql.exe/createdb.exe, if a standard PostgreSQL install
    is present (it is usually not on PATH on Windows)."""
    for root in (Path(r"C:/Program Files/PostgreSQL"), Path(r"C:/Program Files (x86)/PostgreSQL")):
        if root.is_dir():
            for ver in sorted(root.iterdir(), reverse=True):
                if (ver / "bin" / "psql.exe").exists():
                    return str(ver / "bin")
    return None


def _pg_dbname(app_name: str, base: Path) -> str:
    raw = (app_name or base.name or "app").lower()
    name = re.sub(r"[^a-z0-9_]", "_", raw).strip("_")
    if not name or not name[0].isalpha():
        name = "db_" + name
    return name[:63]


def _write_env_file(base: Path, pg: dict | None, dbname: str) -> str | None:
    """Writes a real .env next to any model-generated .env.example, filling in a
    working DATABASE_URL for this machine. Returns the relpath or None."""
    example = base / ".env.example"
    lines, saw_db = [], False
    if example.exists():
        for ln in example.read_text(encoding="utf-8").splitlines():
            if re.match(r"\s*DATABASE_URL\s*=", ln) and pg:
                from urllib.parse import quote
                pw = quote(pg["password"], safe="")
                lines.append(f"DATABASE_URL=postgresql://{pg['user']}:{pw}@{pg['host']}:{pg['port']}/{dbname}")
                saw_db = True
            else:
                lines.append(ln)
    if pg and not saw_db:
        from urllib.parse import quote
        pw = quote(pg["password"], safe="")
        lines.insert(0, f"DATABASE_URL=postgresql://{pg['user']}:{pw}@{pg['host']}:{pg['port']}/{dbname}")
    if not lines:
        return None
    (base / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")
    gi = base / ".gitignore"
    existing = gi.read_text(encoding="utf-8") if gi.exists() else ""
    if ".env" not in existing.split():
        gi.write_text((existing.rstrip() + "\n" if existing else "") + ".env\n", encoding="utf-8")
    return ".env"


def _safe_write_target(base: Path, relpath: str) -> Path:
    """Resolves a model-supplied relative path under `base`, rejecting anything
    that would escape it."""
    raw = (relpath or "").strip().replace("\\", "/")
    rel = raw.lstrip("/")
    parts = Path(rel).parts
    if not rel or raw.startswith("/") or ".." in parts or Path(rel).is_absolute():
        raise ValueError(f"unsafe path: {relpath!r}")
    target = (base / rel).resolve()
    if base != target and base not in target.parents:
        raise ValueError(f"path escapes working folder: {relpath!r}")
    return target


def build_app_stream(spec: str, working_dir: str | None, model: str | None = None,
                     timeout: int = 600):
    """Generates a full project from natural-language `spec` and writes the files
    into `working_dir` (existing files are never overwritten). Yields event
    dicts: status / file / done / error. Also logs the turn to agentmemory_db."""
    ensure_schema()
    try:
        base = _require_build_dir(working_dir)
    except ValueError as e:
        yield {"type": "error", "error": str(e)}
        return

    model_name = model or OLLAMA_MODEL
    remember("user", f"/build {spec}", working_dir=working_dir)
    yield {"type": "status", "text": f"Designing project with {model_name}…"}

    try:
        manifest = _chat_json(model_name, BUILD_SYSTEM_PROMPT, spec, timeout, kind="build")
    except Exception as e:
        msg = f"Generation failed: {e}"
        remember("assistant", msg, working_dir=working_dir)
        yield {"type": "error", "error": msg}
        return

    files = manifest.get("files") or []
    app_name = manifest.get("app_name") or "app"
    summary = manifest.get("summary") or ""
    post_steps = manifest.get("post_steps") or []
    if not files:
        msg = "The model returned a plan with no files."
        remember("assistant", msg, working_dir=working_dir)
        yield {"type": "error", "error": msg}
        return

    yield {"type": "status", "text": f'Writing {len(files)} files for "{app_name}"…'}
    pristine = _pristine_scaffold_files(base)   # untouched folder-scaffold stubs -> overwritable
    created, skipped, rejected = [], [], []
    for f in files:
        relpath = (f or {}).get("path") or ""
        content = (f or {}).get("content")
        if content is None:
            continue
        try:
            target = _safe_write_target(base, relpath)
        except ValueError as e:
            rejected.append(str(e))
            continue
        norm = target.relative_to(base).as_posix()
        if target.exists() and norm not in pristine:
            skipped.append(norm)
            yield {"type": "file", "path": norm, "status": "skipped"}
            continue
        data = content if isinstance(content, str) else json.dumps(content, indent=2)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data, encoding="utf-8")
        status = "replaced" if norm in pristine else "created"
        created.append(norm)
        yield {"type": "file", "path": norm, "status": status}

    # Give the app a working .env for this machine's PostgreSQL.
    pg, pg_bin = _local_pg(), _pg_bin_dir()
    dbname = _pg_dbname(app_name, base)
    env_written = _write_env_file(base, pg, dbname)
    if env_written:
        created.append(env_written)
        yield {"type": "file", "path": env_written, "status": "created"}

    # Normalise the model's steps: DB name -> the one in .env; "flask run" -> the
    # app's own entrypoint (keeps its port, avoids the reserved :5000). venv-guard
    # and createdb "already exists" tolerance are added by the script translators.
    entry = next((e for e in ("run.py", "app.py", "main.py", "wsgi.py", "manage.py")
                  if (base / e).is_file()), None)
    steps = []
    for s in post_steps:
        s = str(s)
        s = re.sub(r"\b(createdb|dropdb)\s+\S+", rf"\1 {dbname}", s)
        s = re.sub(r"(psql\b.*?-d)\s+\S+", rf"\1 {dbname}", s)
        if re.match(r"\s*flask\s+run\b", s):
            s = f"python {entry}" if entry else "flask run --port 5001"
        steps.append(s)
    setup_files = []
    if steps:
        try:
            _res = write_setup_scripts(base, steps, app_name, pg=pg, pg_bin=pg_bin)
            setup_files, steps = _res["files"], _res["steps"] or steps
            for fn in setup_files:
                created.append(fn)
                yield {"type": "file", "path": fn, "status": "created"}
        except Exception as e:  # never fail the whole build over a setup script
            rejected.append(f"setup script: {e}")

    replaced = [p for p in created if p in pristine]
    header = f"**{app_name}**" + (f" — {summary}" if summary else "")
    lines = [header, "", f"Wrote {len(created)} file(s) in `{base}`:"]
    lines += [f"- `{p}`" + ("  _(replaced starter stub)_" if p in replaced else "") for p in created]
    if skipped:
        lines += ["", f"Skipped {len(skipped)} existing file(s) (edited, not stubs):"] + [f"- `{p}`" for p in skipped]
    if rejected:
        lines += ["", f"Rejected {len(rejected)} unsafe path(s):"] + [f"- {e}" for e in rejected]
    if env_written and pg:
        lines += ["", f"`.env` points at your local PostgreSQL, database **`{dbname}`** "
                  f"(created by the setup script)."]
    if steps:
        lines += ["", "**Next steps:**"] + [f"{i + 1}. {s}" for i, s in enumerate(steps)]
        if setup_files:
            lines += ["", f"Or just run **`{setup_files[0]}`** (Windows) / "
                      f"**`bash {setup_files[1]}`** — DB credentials and paths are baked in."]
    report = "\n".join(lines)
    (base / SCAFFOLD_MANIFEST).unlink(missing_ok=True)  # folder is a real project now
    remember("assistant", report, working_dir=working_dir, model=model_name)
    HUB.emit("build.done", {"model": model_name, "spec": spec, "app_name": app_name,
                            "base": str(base), "created": created})
    yield {"type": "done", "reply": report, "created": created, "skipped": skipped}


# --- /research : multi-agent decompose -> per-subtask model -> synthesise ---

_MODEL_HINTS = {
    "qwen2.5:3b-instruct": "fast, small — quick lookups, extraction, short factual answers",
    "qwen2.5:7b-instruct": "balanced — synthesis, comparison, general writing",
    "qwen2.5-coder:7b": "code, APIs, libraries, configuration",
    "qwen3-vl:8b": "images, screenshots, diagrams",
    "llama3.1:8b": "general instruct model",
    "gpt-oss:120b-cloud": "strong reasoning (Ollama cloud, free tier)",
    "openrouter/openai/gpt-oss-120b": "strong reasoning and planning, fast and cheap",
    "openrouter/z-ai/glm-5.2": "deep step-by-step reasoning (slow)",
    "openrouter/moonshotai/kimi-k3": "hardest analysis, long context (expensive)",
    "openrouter/moonshotai/kimi-k2.5": "capable general model, economical",
    "openrouter/qwen/qwen3-vl-235b-a22b-instruct": "large multimodal — images, documents, charts",
}

DECOMPOSE_SYSTEM = """You are a research lead. Break the user's question into 2 to {max}
focused, self-contained sub-questions that together fully cover it, with minimal
overlap. Assign each the single best model from the list.

Available models (name — strength):
{menu}

Respond with ONLY a JSON object:
{{
  "plan": "<1-2 sentences on the overall approach>",
  "subtasks": [
    {{"question": "<self-contained sub-question; no pronouns pointing back at the main question>",
      "model": "<exact model name from the list>",
      "why": "<short reason>"}}
  ]
}}
Model choice guidance:
- Local models (no 'openrouter/' prefix, no '-cloud') run ONE AT A TIME. openrouter/*
  and *-cloud models run in parallel. So if you create 3+ independent sub-questions,
  put most of them on different openrouter/* models so they run concurrently — only
  keep one or two on a local model.
- Match the model to the work: coder model for code/library questions, a multimodal
  model only when an image or document is involved, a reasoning/'deep' model for
  genuinely hard analysis, a fast local model for simple lookups.
- Do not send every sub-question to the same model."""

SUBAGENT_SYSTEM = """You are a research specialist. Answer ONLY the question below,
thoroughly and concretely. Format as a short brief: several '- ' bullet key
findings, then a final '- Caveats:' bullet for anything uncertain or unknown. Be
specific — names, numbers, mechanisms. If you do not know, say so; do not guess."""

SUBAGENT_SPLIT_HINT = """

If — and only if — this question genuinely has 2 or 3 independent parts that each
deserve their own focused investigation, do NOT answer it yourself. Instead reply
with exactly one line:
SPLIT: [{{"question": "<part>", "model": "<model name or omit>"}}, ...]
Otherwise answer it directly as instructed above."""

SUBAGENT_SYNTH = """You are a research specialist. Your sub-agents investigated the
parts of your question. Write your brief for the parent: merge their findings into
'- ' bullets, drop repetition, and end with '- Caveats:'. Do not invent anything
they did not report."""

SYNTH_SYSTEM = """You are a research lead writing the final answer from your team's
de-duplicated findings. Produce a cohesive report that directly answers the user's
question: integrate the findings, call out where they agree, disagree, or leave
gaps, and end with a short '## Bottom line'. Use markdown headings and bullets. Do
not merely restate the findings list and do not invent facts it lacks."""

DEDUP_SYSTEM = """You are a research editor. From the briefs below, produce ONE
de-duplicated list of distinct findings. Merge findings that make the same point —
even if worded differently or from different sub-questions — into a single bullet,
and tag that bullet with every [path] that supports it, e.g. "(from 1, 2.1)". Drop
bullets that only restate a question. Output markdown bullets only, one finding
per line, most important first."""


def _available_models() -> list[str]:
    try:
        names = [m["name"] for m in list_models_detailed()]
    except Exception:
        names = []
    for m in (RESEARCH_ORCHESTRATOR_MODEL, OLLAMA_MODEL):
        if m and m not in names:
            names.append(m)
    return names


def _research_model_menu(available: list[str]) -> str:
    return "\n".join(f"- {n} — {_MODEL_HINTS.get(n, 'general model')}" for n in available)


def _backend_of(model: str) -> str:
    if HUB.adapter_for(model) is not None:
        return "plugin"
    if is_openrouter_model(model):
        return "openrouter"
    if is_cloud_model(model):
        return "ollama_cloud"
    return "ollama_local"


def _pick_model(picked: str | None, available: list[str], fallback: str) -> str:
    if picked in available:
        return picked
    for a in available:                       # tolerate a slug given without the prefix
        if picked and (a.endswith(picked) or a.split("/")[-1] == picked):
            return a
    return fallback


def _research_start(question, model, working_dir):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO research_runs (question, orchestrator_model, working_dir) "
                    "VALUES (%s, %s, %s) RETURNING id", (question, model, working_dir))
        rid = cur.fetchone()[0]
        conn.commit()
        return rid


def _research_save_plan(run_id, plan):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("UPDATE research_runs SET plan = %s WHERE id = %s", (plan, run_id))
        conn.commit()


def _research_add_task(run_id, seq, question, model, depth=1, path=None):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO research_tasks (run_id, seq, question, model, depth, path) "
                    "VALUES (%s, %s, %s, %s, %s, %s)", (run_id, seq, question, model, depth, path))
        conn.commit()


def _research_update_task(run_id, path, note, status, ms):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("UPDATE research_tasks SET note = %s, status = %s, ms = %s "
                    "WHERE run_id = %s AND path = %s", (note, status, ms, run_id, path))
        conn.commit()


def _research_finish(run_id, status, report, raw=None, distinct=None):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("UPDATE research_runs SET status = %s, report = %s, "
                    "findings_raw = %s, findings_distinct = %s WHERE id = %s",
                    (status, report, raw, distinct, run_id))
        conn.commit()


# --- v3: recursive research tree, shared scratchpad, finding dedup ----------

def _truncate(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


class _ResearchTree:
    """Runs the subagent tree: nodes are plain threads, model calls are gated
    (local models serialised through a lock, cloud/OpenRouter through a
    semaphore). Events are pushed onto `q` for the streaming generator to drain.
    A node may return `SPLIT: [...]` (up to RESEARCH_MAX_DEPTH) to spawn children;
    it then writes its own brief from theirs. All briefs land in a shared
    scratchpad that later nodes and the dedup step read."""

    def __init__(self, run_id, orch, available, timeout):
        self.run_id, self.orch, self.available, self.timeout = run_id, orch, available, timeout
        self.q = Queue()
        self.local_lock = Lock()
        self.cloud_sem = Semaphore(max(1, RESEARCH_MAX_PARALLEL))
        self.scratch, self.scratch_lock = [], Lock()
        self.count, self.count_lock = 0, Lock()

    def budget(self) -> bool:
        with self.count_lock:
            if self.count >= RESEARCH_MAX_NODES:
                return False
            self.count += 1
            return True

    def _ask(self, model, system, user, kind="research.sub"):
        gate = self.local_lock if _backend_of(model) == "ollama_local" else self.cloud_sem
        with gate:
            return ask_qwen(user, context=system, model=model, timeout=self.timeout, kind=kind)

    def _scratch_context(self) -> str:
        with self.scratch_lock:
            recent = self.scratch[-8:]
        if not recent:
            return ""
        body = "\n".join(f"[{s['path']}] {s['question']}\n{_truncate(s['answer'], 400)}" for s in recent)
        return f"PRIOR FINDINGS FROM THE TEAM (build on these, don't repeat them):\n{body}\n\n"

    def run_node(self, path: str, question: str, model: str, depth: int, out: list, idx: int):
        t0 = time.time()
        self.q.put({"type": "task", "path": path, "model": model, "depth": depth, "state": "run"})
        _research_add_task(self.run_id, int(path.split(".")[0]), question, model, depth, path)
        try:
            system = SUBAGENT_SYSTEM + (SUBAGENT_SPLIT_HINT if depth < RESEARCH_MAX_DEPTH else "")
            raw = self._ask(model, system, self._scratch_context() + f"Your question:\n{question}")
            m = re.match(r"\s*SPLIT:\s*(\[.*])\s*$", raw, re.S)
            if m and depth < RESEARCH_MAX_DEPTH:
                try:
                    kids = json.loads(m.group(1))[:3]
                except json.JSONDecodeError:
                    kids = []
                kids = [k for k in kids if (k or {}).get("question")]
                if kids:
                    child_out = self._run_children(path, kids, depth + 1)
                    self.q.put({"type": "spawn", "path": path, "children": len(child_out)})
                    briefs = "\n\n".join(f"- {c['question']}\n{c['answer']}" for c in child_out)
                    answer = self._ask(model, SUBAGENT_SYNTH,
                                       f"Your question:\n{question}\n\nSub-agent briefs:\n{briefs}")
                else:
                    answer = self._ask(model, SUBAGENT_SYSTEM, f"Your question:\n{question}")
            else:
                answer = raw
            with self.scratch_lock:
                self.scratch.append({"path": path, "question": question, "answer": answer})
            _research_update_task(self.run_id, path, answer, "done", int((time.time() - t0) * 1000))
            self.q.put({"type": "task", "path": path, "model": model, "depth": depth,
                        "state": "done", "ms": int((time.time() - t0) * 1000)})
            out[idx] = {"path": path, "question": question, "answer": answer}
        except Exception as e:
            note = f"(could not be answered: {e})"
            _research_update_task(self.run_id, path, note, "error", int((time.time() - t0) * 1000))
            self.q.put({"type": "task", "path": path, "model": model, "depth": depth,
                        "state": "error", "ms": int((time.time() - t0) * 1000)})
            out[idx] = {"path": path, "question": question, "answer": note}

    def _run_children(self, parent_path, kids, depth):
        out = [None] * len(kids)
        threads = []
        for i, k in enumerate(kids):
            if not self.budget():
                out[i] = {"path": f"{parent_path}.{i + 1}", "question": k.get("question", ""),
                          "answer": "(skipped: research node budget reached)"}
                continue
            model = _pick_model(k.get("model"), self.available, self.orch)
            t = Thread(target=self.run_node,
                       args=(f"{parent_path}.{i + 1}", k["question"], model, depth, out, i))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        return [o for o in out if o]


def _dedup_findings(model, question, scratch, timeout):
    """LLM merge of overlapping findings across all briefs -> a single distinct
    list. Returns {text, raw, distinct}. `raw`/`distinct` are bullet counts."""
    briefs = "\n\n".join(f"[{s['path']}] {s['question']}\n{s['answer']}" for s in scratch)
    raw = sum(len(re.findall(r"(?m)^\s*[-*]\s+\S", s["answer"])) for s in scratch)
    if not RESEARCH_DEDUP or not briefs.strip():
        return {"text": briefs, "raw": raw, "distinct": raw}
    try:
        text = ask_qwen(f"Question under research:\n{question}\n\nBriefs:\n{briefs}",
                        context=DEDUP_SYSTEM, model=model, timeout=timeout, kind="research.dedup")
    except Exception:
        return {"text": briefs, "raw": raw, "distinct": raw}
    distinct = len(re.findall(r"(?m)^\s*[-*]\s+\S", text)) or raw
    return {"text": text, "raw": raw, "distinct": distinct}


def research_stream(question: str, working_dir: str | None = None,
                    model: str | None = None, timeout: int = RESEARCH_SUBTASK_TIMEOUT):
    """Multi-agent research. A capable orchestrator decomposes the question,
    per-subtask models answer (cloud/OpenRouter in parallel, local models
    serialised through a lock), then the orchestrator synthesises one report.
    Yields status / plan / task / done / error events; logs to agentmemory_db."""
    ensure_schema()
    started = time.time()
    orch = model or RESEARCH_ORCHESTRATOR_MODEL
    available = _available_models()
    remember("user", f"/research {question}", working_dir=working_dir)
    run_id = _research_start(question, orch, working_dir)
    yield {"type": "status", "text": f"Planning with {orch}…"}

    try:
        sys_prompt = DECOMPOSE_SYSTEM.format(max=RESEARCH_MAX_SUBTASKS,
                                             menu=_research_model_menu(available))
        plan = _chat_json(orch, sys_prompt, question, timeout=max(timeout, 120), kind="research.plan")
        raw = (plan.get("subtasks") or [])[:RESEARCH_MAX_SUBTASKS]
        if not raw:
            raise ValueError("planner returned no subtasks")
    except Exception as e:
        msg = f"Planning failed: {e}"
        _research_finish(run_id, "error", msg)
        remember("assistant", msg, working_dir=working_dir)
        yield {"type": "error", "error": msg}
        return

    subtasks = []
    for i, st in enumerate(raw, 1):
        q = (st.get("question") or "").strip()
        if not q:
            continue
        subtasks.append({"id": i, "question": q,
                         "model": _pick_model(st.get("model"), available, orch)})
    _research_save_plan(run_id, plan.get("plan", ""))
    yield {"type": "plan", "text": plan.get("plan", ""),
           "subtasks": [{"id": s["id"], "path": str(s["id"]), "model": s["model"],
                         "question": s["question"]} for s in subtasks]}

    # --- run the tree: one thread per root subtask, recursion inside ---
    tree = _ResearchTree(run_id, orch, available, timeout)
    roots = [None] * len(subtasks)
    threads = []
    for i, s in enumerate(subtasks):
        tree.budget()
        t = Thread(target=tree.run_node,
                   args=(str(s["id"]), s["question"], s["model"], 1, roots, i))
        t.start()
        threads.append(t)

    def _join_all():
        for t in threads:
            t.join()
        tree.q.put({"__done__": True})

    Thread(target=_join_all, daemon=True).start()
    while True:
        ev = tree.q.get()
        if ev.get("__done__"):
            break
        yield ev

    # --- dedup overlapping findings across the whole tree ---
    yield {"type": "status", "text": "De-duplicating findings…"}
    merged = _dedup_findings(orch, question, tree.scratch, timeout=max(timeout, 180))
    yield {"type": "dedup", "raw": merged["raw"], "distinct": merged["distinct"],
           "nodes": tree.count}

    # --- synthesise from the deduped list ---
    yield {"type": "status", "text": f"Synthesising with {orch}…"}
    try:
        report = ask_qwen(f"User's question:\n{question}\n\nDistinct findings:\n\n{merged['text']}",
                          context=SYNTH_SYSTEM, model=orch, timeout=max(timeout, 240), kind="research.synth")
    except Exception as e:
        report = f"Synthesis step failed ({e}). Findings below.\n\n{merged['text']}"

    _research_finish(run_id, "done", report, merged["raw"], merged["distinct"])
    remember("assistant", report, working_dir=working_dir, model=orch)
    HUB.emit("research.finish", {"question": question, "report": report,
                                 "nodes": tree.count, "run_id": run_id})
    yield {"type": "done", "reply": report, "nodes": tree.count,
           "raw": merged["raw"], "distinct": merged["distinct"],
           "seconds": round(time.time() - started, 1)}


# --- request_log stats + spend budget -------------------------------------

def _rows_to_dicts(cur):
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def request_stats(days: int = 30) -> dict:
    """Aggregated request_log for the stats page."""
    ensure_schema()
    win = f"ts > now() - interval '{int(days)} days'"
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(f"""SELECT count(*) AS calls,
              coalesce(sum(cost_usd), 0)::float8 AS cost,
              coalesce(sum(prompt_tokens), 0) AS in_tokens,
              coalesce(sum(completion_tokens), 0) AS out_tokens,
              sum((NOT ok)::int) AS errors
            FROM request_log WHERE {win}""")
        totals = _rows_to_dicts(cur)[0]
        cur.execute(f"""SELECT model, backend, count(*) AS calls,
              round(avg(tok_per_s)::numeric, 1)::float8 AS avg_tok_s,
              round(avg(ms)::numeric)::int AS avg_ms,
              coalesce(sum(prompt_tokens), 0) AS in_tokens,
              coalesce(sum(completion_tokens), 0) AS out_tokens,
              round(coalesce(sum(cost_usd), 0)::numeric, 4)::float8 AS cost,
              sum((NOT ok)::int) AS errors
            FROM request_log WHERE {win}
            GROUP BY model, backend ORDER BY calls DESC""")
        by_model = _rows_to_dicts(cur)
        cur.execute(f"""SELECT kind, count(*) AS calls,
              round(coalesce(sum(cost_usd), 0)::numeric, 4)::float8 AS cost
            FROM request_log WHERE {win} GROUP BY kind ORDER BY calls DESC""")
        by_kind = _rows_to_dicts(cur)
        cur.execute("""SELECT to_char(ts, 'MM-DD HH24:MI') AS ts, model, kind,
              completion_tokens AS out_tokens, ms, tok_per_s,
              round(cost_usd::numeric, 5)::float8 AS cost, ok
            FROM request_log ORDER BY id DESC LIMIT 50""")
        recent = _rows_to_dicts(cur)
    return {"days": days, "totals": totals, "by_model": by_model,
            "by_kind": by_kind, "recent": recent, "budget": budget_status()}


def month_openrouter_cost() -> float:
    """Sum of OpenRouter spend since the start of the current calendar month."""
    ensure_schema()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT coalesce(sum(cost_usd), 0)::float8 FROM request_log "
                    "WHERE backend = 'openrouter' AND ts >= date_trunc('month', now())")
        return float(cur.fetchone()[0] or 0.0)


def budget_status() -> dict:
    """For the composer warning banner. `over` is True once spend crosses the cap."""
    spent = month_openrouter_cost()
    budget = OPENROUTER_MONTHLY_BUDGET
    return {
        "budget": budget,
        "spent": round(spent, 4),
        "pct": round(spent / budget * 100, 1) if budget else None,
        "over": bool(budget) and spent >= budget,
        "near": bool(budget) and spent >= 0.8 * budget,
    }


# Load plugins now that every name they might reference is defined.
try:
    HUB.load()
except Exception:  # a plugin blowing up must never stop the harness importing
    pass


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["stats"]:
        import json as _json
        print(_json.dumps(request_stats(int(sys.argv[2]) if sys.argv[2:] else 30), indent=2))
    else:
        prompt = " ".join(sys.argv[1:]) or "Summarize the memory tiers configured for this workspace."
        print(query_memory_system(prompt))
