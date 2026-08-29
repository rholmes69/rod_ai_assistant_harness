"""
Local harness UI for agent_memory.py — a small Flask app, not a hosted service.
Run with: python webapp/app.py
Then open: http://localhost:5000
"""

import base64
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # so `import agent_memory` resolves

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

import agent_memory as am

app = Flask(__name__)


@app.after_request
def no_store_api_responses(response):
    # /api/* responses reflect live DB/Ollama state — never let the browser
    # serve a cached copy on a plain refresh.
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/")
def index():
    return render_template("index.html", model=am.OLLAMA_MODEL)


@app.route("/stats")
def stats_page():
    return render_template("stats.html")


@app.route("/api/stats")
def api_stats():
    try:
        days = max(1, min(365, int(request.args.get("days", 30))))
        return jsonify(am.request_stats(days))
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/budget")
def api_budget():
    try:
        return jsonify(am.budget_status())
    except Exception as e:
        return jsonify({"error": str(e)}), 502


def _image_url(image_path):
    return f"/{image_path}" if image_path else None


def _row_to_dict(r):
    """memory_entries row tuple -> JSON-friendly dict. Column order matches
    agent_memory._ROW_COLS: id, role, content, created_at, image_path,
    working_dir, model."""
    return {
        "id": r[0],
        "role": r[1],
        "content": r[2],
        "created_at": r[3].isoformat(),
        "image_url": _image_url(r[4]),
        "working_dir": r[5] if len(r) > 5 else None,
        "model": r[6] if len(r) > 6 else None,
    }


@app.route("/api/models")
def api_models():
    try:
        detailed = am.list_models_detailed()
        return jsonify({
            "models": [m["name"] for m in detailed],
            "detailed": detailed,
            "current": am.OLLAMA_MODEL,
            "vision_model": am.first_vision_model(detailed),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/recents")
def api_recents():
    try:
        rows = am.recall_prompts(limit=20)
        return jsonify({"recents": [_row_to_dict(r) for r in rows]})
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/turn/<int:entry_id>")
def api_turn(entry_id):
    try:
        rows = am.get_turn(entry_id)
        turn = [_row_to_dict(r) for r in rows]
        if not turn or turn[0]["role"] != "user":
            return jsonify({"error": "no such prompt"}), 404
        return jsonify({"turn": turn})
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/images/<path:filename>")
def serve_image(filename):
    return send_from_directory(am.IMAGES_DIR, filename)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "no file provided"}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "empty filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        return jsonify({"error": f"unsupported image type: {ext}"}), 400

    am.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{ext}"
    save_path = am.IMAGES_DIR / filename
    file.save(save_path)

    b64 = base64.b64encode(save_path.read_bytes()).decode("ascii")
    rel_path = f"images/{filename}"
    return jsonify({"path": rel_path, "url": _image_url(rel_path), "b64": b64})


def _extract_title(text: str, fallback: str) -> str:
    lines = text.splitlines()
    # A leading YAML frontmatter block (--- ... ---) carries its own `name:` field,
    # which is a better title than whatever heading happens to follow it.
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                for fm_line in lines[1:i]:
                    if fm_line.strip().startswith("name:"):
                        return fm_line.split(":", 1)[1].strip()
                lines = lines[i + 1:]
                break
    for line in lines:
        if line.strip():
            return line.lstrip("# ").strip()
    return fallback


@app.route("/api/memory-files")
def api_memory_files():
    files = []
    for path in sorted(am.MEMORY_DIR.rglob("*.md")):
        rel = path.relative_to(am.MEMORY_DIR)
        title = _extract_title(path.read_text(encoding="utf-8"), fallback=str(rel))
        files.append({"path": str(rel), "title": title})
    return jsonify({"files": files})


@app.route("/api/projects")
def api_projects_list():
    """Browse folders under PROJECTS_ROOT for the working-folder picker."""
    try:
        return jsonify(am.list_projects(request.args.get("path", "")))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/projects", methods=["POST"])
def api_projects_create():
    """Create a new project folder + starter files. Body: {name, kind, path?}."""
    data = request.get_json(force=True) or {}
    name = (data.get("name") or "").strip()
    kind = (data.get("kind") or "").strip().lower()
    parent = data.get("path") or ""
    if not name:
        return jsonify({"error": "name is required"}), 400
    if kind not in am.PROJECT_KINDS:
        return jsonify({"error": f"kind must be one of {list(am.PROJECT_KINDS)}"}), 400
    try:
        return jsonify(am.create_project(name, kind, parent))
    except (ValueError, FileExistsError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True) or {}
    message = (data.get("message") or "").strip()
    model = data.get("model") or None
    working_dir = data.get("working_dir") or None
    if not message:
        return jsonify({"error": "message is required"}), 400

    try:
        reply = am.query_memory_system(message, model=model, working_dir=working_dir)
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 502


# --- plugins ---------------------------------------------------------------

@app.route("/api/plugins")
def api_plugins():
    return jsonify({
        "plugins": am.HUB.summary(),
        "commands": [{"prefix": p, "help": e["help"], "plugin": e["plugin"]}
                     for p, e in am.HUB.commands.items()],
        "nav_items": am.HUB.nav_items,
    })


@app.route("/api/plugins/reload", methods=["POST"])
def api_plugins_reload():
    am.HUB.load()
    return jsonify({"plugins": am.HUB.summary()})


@app.route("/api/plugins/add", methods=["POST"])
def api_plugins_add():
    url = ((request.get_json(force=True) or {}).get("url") or "").strip()
    if not url:
        return jsonify({"error": "url is required"}), 400
    try:
        name = am.HUB.add_from_url(url)
        return jsonify({"name": name, "plugins": am.HUB.summary()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/plugins/<name>", methods=["POST"])
def api_plugin_toggle(name):
    data = request.get_json(force=True) or {}
    try:
        if data.get("remove"):
            am.HUB.remove(name)
        else:
            am.HUB.set_enabled(name, bool(data.get("enabled")))
        return jsonify({"plugins": am.HUB.summary()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/command/stream", methods=["POST"])
def api_command_stream():
    """Run a plugin-registered slash command. Body: {command, spec, model?, working_dir?}."""
    data = request.get_json(force=True) or {}
    command = (data.get("command") or "").strip()
    if not command.startswith("/"):
        command = "/" + command
    spec = data.get("spec") or ""
    model = data.get("model") or None
    working_dir = data.get("working_dir") or None

    def generate():
        try:
            for event in am.HUB.run_command(command, spec, model=model, working_dir=working_dir):
                yield json.dumps(event) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


@app.route("/plugin/<slug>/<path:sub>")
def plugin_page(slug, sub):
    html = am.HUB.render_page(slug, sub, request.args.to_dict())
    if html is None:
        return "plugin page not found", 404
    return Response(html, mimetype="text/html")


@app.route("/api/build/stream", methods=["POST"])
def api_build_stream():
    """Scaffold a whole app from a spec into the working folder. Body:
    {spec, model?, working_dir}. Streams status/file/done/error events."""
    data = request.get_json(force=True) or {}
    spec = (data.get("spec") or "").strip()
    model = data.get("model") or None
    working_dir = data.get("working_dir") or None
    if not spec:
        return jsonify({"error": "spec is required"}), 400

    def generate():
        try:
            for event in am.build_app_stream(spec, working_dir, model=model):
                yield json.dumps(event) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


@app.route("/api/setup/stream", methods=["POST"])
def api_setup_stream():
    """Generate setup.bat + setup.sh in the working folder. Body:
    {steps?, working_dir}. Bare (no steps) reuses the last /build's Next steps."""
    data = request.get_json(force=True) or {}
    steps = data.get("steps") or ""
    working_dir = data.get("working_dir") or None

    def generate():
        try:
            for event in am.generate_setup_stream(working_dir, steps):
                yield json.dumps(event) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


@app.route("/api/research/stream", methods=["POST"])
def api_research_stream():
    """Multi-agent research: decompose -> per-subtask model -> synthesise.
    Body: {question, model?, working_dir?}. Streams status/plan/task/done/error."""
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "").strip()
    model = data.get("model") or None
    working_dir = data.get("working_dir") or None
    if not question:
        return jsonify({"error": "question is required"}), 400

    def generate():
        try:
            for event in am.research_stream(question, working_dir=working_dir, model=model):
                yield json.dumps(event) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


@app.route("/api/chat/stream", methods=["POST"])
def api_chat_stream():
    data = request.get_json(force=True) or {}
    message = (data.get("message") or "").strip()
    model = data.get("model") or None
    image_b64 = data.get("image_b64") or None
    image_path = data.get("image_path") or None
    working_dir = data.get("working_dir") or None
    if not message:
        return jsonify({"error": "message is required"}), 400

    def generate():
        try:
            for event in am.query_memory_system_stream(
                message, model=model, image_b64=image_b64, image_path=image_path,
                working_dir=working_dir,
            ):
                yield json.dumps(event) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
