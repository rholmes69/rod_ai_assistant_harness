"""
example_echo — a reference plugin showing every hook point.

Enable it from Settings -> Plugins (or add "example_echo" to plugins/config.json
under "enabled"), then try `/echo hello` in the chat.
"""

NAME = "example_echo"
DESCRIPTION = "Reference plugin: /echo command, a context note, a chat.done listener, a panel."


def register(hub):

    # 1. A streaming slash command. `ctx` gives you ctx.ask / ctx.ask_stream /
    #    ctx.db() / ctx.emit(), plus ctx.model and ctx.working_dir.
    @hub.command("/echo", help="echo the text back, optionally rephrased by the model")
    def echo(spec, ctx):
        spec = spec.strip()
        if not spec:
            yield {"type": "done", "reply": "Usage: `/echo <text>`"}
            return
        yield {"type": "status", "text": "echo plugin running…"}
        if spec.startswith("rephrase "):
            reply = ctx.ask(f"Rephrase this in one short sentence: {spec[9:]}",
                            system="You rephrase text. Reply with only the rephrasing.")
        else:
            reply = f"**echo:** {spec}"
        yield {"type": "done", "reply": reply}

    # 2. Extra text injected into the system context on every chat turn.
    @hub.context_provider
    def note(model, working_dir):
        return "The 'example_echo' plugin is loaded. It adds an /echo command."

    # 3. A lifecycle listener. Events: chat.done, build.done, research.finish.
    @hub.on("chat.done")
    def after_chat(payload):
        # payload: {model, prompt, reply, working_dir, tokens}
        print(f"[example_echo] chat.done via {payload.get('model')} "
              f"({payload.get('tokens')} tokens)")

    # 4. A sidebar link + a page served at /plugin/example_echo/panel
    hub.add_nav_item("Echo panel", "/plugin/example_echo/panel")

    @hub.page("example_echo", "panel")
    def panel(args):
        return (
            "<!doctype html><meta charset='utf-8'>"
            "<title>example_echo</title>"
            "<body style='font-family:system-ui;background:#0b0f19;color:#e7eaf0;padding:32px'>"
            "<h1>example_echo panel</h1>"
            "<p>This HTML is served by a plugin. Query args: "
            f"<code>{args}</code></p>"
            "<p><a style='color:#6ea8ff' href='/'>&larr; back to chat</a></p>"
        )

    # 5. Cleanup, run before a reload/disable.
    @hub.on_dispose
    def cleanup():
        print("[example_echo] disposed")
