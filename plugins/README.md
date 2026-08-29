# Plugins

Drop a single `.py` file here. It must define, at module level:

```python
NAME = "my_plugin"                 # kebab/snake, matches the filename
DESCRIPTION = "one line"           # optional

def register(hub):
    ...
```

Enable it from **Settings → Plugins** in the web UI, or add its `NAME` to the
`"enabled"` list in `config.json`. `config.json` is per-machine (gitignored);
url-fetched plugins are recorded under `"sources"` and their files are deleted
when you remove them.

## Generating one from a prompt

`/plugin <describe what it should do>` in the chat has the selected model write a
whole `plugins/<name>.py` against the API below, then writes it, enables it, and
loads it. `/plugin list` shows what's installed. New commands become clickable
after a page reload. Always read the generated file — plugins run with full
process access.

## Hook points (`hub.`)

| Call | Effect |
|---|---|
| `@hub.command("/name", help="…")` | a streaming slash command; handler `(spec, ctx) -> yields event dicts` (`{"type":"status"/"chunk"/"done"/"error", …}`) |
| `@hub.context_provider` | `fn(model, working_dir) -> str` — text injected into the system context each turn |
| `@hub.on("chat.done" \| "build.done" \| "research.finish")` | lifecycle listener `fn(payload)` |
| `hub.add_nav_item(label, url)` | a sidebar link |
| `@hub.page("slug", "path")` | `fn(args) -> html` served at `/plugin/<slug>/<path>` |
| `hub.register_model_adapter(prefix, adapter)` | a model backend; adapter has `list_models()`, `chat(messages, model, timeout)`, and optionally `stream(...)` |
| `@hub.on_dispose` | cleanup, run before reload/disable |

`ctx` inside a command handler: `ctx.ask(prompt, system=…, model=…)`,
`ctx.ask_stream(…)`, `ctx.db()` (a psycopg2 connection), `ctx.emit(event, payload)`,
`ctx.model`, `ctx.working_dir`.

Everything is best-effort — a plugin that raises is skipped with its traceback
shown in Settings; it never crashes the harness.

**Plugins run with full process access.** Only enable code you trust.

See `example_echo.py`.
