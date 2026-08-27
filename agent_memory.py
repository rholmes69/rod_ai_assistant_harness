"""
agent_memory.py
Minimal harness: Qwen (via Ollama) as the reasoning "brain", backed by two stores —
the ./memory/*.md convention files (context) and agentmemory_db in Postgres (episodic log).

Not a framework — just enough wiring to test that the pieces work together:
  1. load_markdown_memory()  -> reads ./memory/*.md as system context
  2. ask_qwen(prompt)        -> sends context + prompt to Qwen via Ollama
  3. remember() / recall()   -> logs each exchange to agentmemory_db
"""

import json
import os
from pathlib import Path

import psycopg2
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))
DATABASE_URL = os.getenv("DATABASE_URL")
MEMORY_DIR = Path(__file__).parent / "memory"
IMAGES_DIR = Path(__file__).parent / "webapp" / "images"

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


def ask_qwen(prompt: str, context: str = "", history: list | None = None,
             model: str | None = None, timeout: int = OLLAMA_TIMEOUT) -> str:
    """Sends a chat request to Qwen via the Ollama /api/chat endpoint.

    `history` is a list of {"role": "user"|"assistant", "content": str} turns,
    inserted between the system context and the new prompt so Qwen sees prior
    exchanges, not just the file-based memory.
    """
    messages = []
    if context:
        messages.append({"role": "system", "content": context})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={"model": model or OLLAMA_MODEL, "messages": messages, "stream": False},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def ask_qwen_stream(prompt: str, context: str = "", history: list | None = None,
                     model: str | None = None, timeout: int = OLLAMA_TIMEOUT, image_b64: str | None = None):
    """Streaming counterpart to ask_qwen(). Yields dicts:
      {"type": "chunk", "text": str}                          -- one text delta
      {"type": "done", "eval_count", "eval_duration",
                "total_duration", "reply": full text}          -- final summary

    If `image_b64` is given, it's attached to the user message (base64, no
    data: prefix) for a vision-capable model. `model` should be a
    vision-capable model in that case — plain Qwen has no vision capability.
    """
    messages = []
    if context:
        messages.append({"role": "system", "content": context})
    if history:
        messages.extend(history)
    user_msg = {"role": "user", "content": prompt}
    if image_b64:
        user_msg["images"] = [image_b64]
    messages.append(user_msg)

    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={"model": model or OLLAMA_MODEL, "messages": messages, "stream": True},
        timeout=timeout,
        stream=True,
    )
    resp.raise_for_status()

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


def list_models() -> list[str]:
    """Returns model names available on the configured Ollama host."""
    resp = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=8)
    resp.raise_for_status()
    return [m["name"] for m in resp.json().get("models", [])]


def list_models_detailed() -> list[dict]:
    """Returns [{"name": ..., "capabilities": [...]}] for each model on the
    host, so callers can pick a vision-capable model for image messages."""
    resp = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=8)
    resp.raise_for_status()
    return [
        {"name": m["name"], "capabilities": m.get("capabilities", [])}
        for m in resp.json().get("models", [])
    ]


def first_vision_model(detailed: list[dict] | None = None) -> str | None:
    """Returns the name of the first model on the host advertising vision
    capability, or None if none do."""
    detailed = detailed if detailed is not None else list_models_detailed()
    for m in detailed:
        if "vision" in m.get("capabilities", []):
            return m["name"]
    return None


def get_connection():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg2.connect(DATABASE_URL)


def ensure_schema():
    """Creates the memory_entries table if it doesn't already exist, and adds
    the image_path column if it's missing (for pre-existing tables)."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_entries (
                id SERIAL PRIMARY KEY,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                image_path TEXT
            )
            """
        )
        cur.execute("ALTER TABLE memory_entries ADD COLUMN IF NOT EXISTS image_path TEXT")
        conn.commit()


def remember(role: str, content: str, image_path: str | None = None) -> int:
    """Logs one exchange turn (role: 'user' or 'assistant') and returns its id."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO memory_entries (role, content, image_path) VALUES (%s, %s, %s) RETURNING id",
            (role, content, image_path),
        )
        entry_id = cur.fetchone()[0]
        conn.commit()
        return entry_id


def recall(limit: int = 10):
    """Returns the most recent `limit` entries, oldest first."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, role, content, created_at, image_path FROM memory_entries "
            "ORDER BY id DESC LIMIT %s",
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
            "SELECT id, role, content, created_at, image_path FROM memory_entries "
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
            "SELECT id, role, content, created_at, image_path FROM memory_entries "
            "WHERE id >= %s ORDER BY id ASC LIMIT 2",
            (user_entry_id,),
        )
        return cur.fetchall()


def _build_context_and_history(history_limit: int = 10):
    """Shared setup for both query_memory_system() and its streaming twin:
    ensures the schema exists, builds the system context, and recalls prior
    turns as chat history."""
    ensure_schema()
    context = ARCHITECTURE_NOTE + "\n\n" + load_markdown_memory()
    prior_rows = recall(limit=history_limit)
    history = [
        {"role": role, "content": content}
        for _id, role, content, _created_at, _image_path in prior_rows
        if role in ("user", "assistant")
    ]
    return context, history


def query_memory_system(user_prompt: str, history_limit: int = 10, model: str | None = None,
                         timeout: int = OLLAMA_TIMEOUT) -> str:
    """End-to-end: load file memory as context, recall prior turns from
    agentmemory_db, ask Qwen, then log this turn for future recall."""
    context, history = _build_context_and_history(history_limit)
    remember("user", user_prompt)
    answer = ask_qwen(user_prompt, context=context, history=history, model=model, timeout=timeout)
    remember("assistant", answer)
    return answer


def query_memory_system_stream(user_prompt: str, history_limit: int = 10, model: str | None = None,
                                timeout: int = OLLAMA_TIMEOUT, image_b64: str | None = None,
                                image_path: str | None = None):
    """Streaming counterpart to query_memory_system(). Yields the same event
    dicts as ask_qwen_stream(); logs the user turn immediately (with
    image_path if an image was attached) and the assistant turn once the
    "done" event arrives with the full text."""
    context, history = _build_context_and_history(history_limit)
    remember("user", user_prompt, image_path=image_path)
    reply_logged = False
    try:
        for event in ask_qwen_stream(user_prompt, context=context, history=history,
                                      model=model, timeout=timeout, image_b64=image_b64):
            if event["type"] == "done":
                remember("assistant", event["reply"])
                reply_logged = True
            yield event
    finally:
        # If the stream was cut short (client hit Stop / disconnected) before
        # a "done" event, the user turn above would otherwise have no paired
        # assistant row -- get_turn() assumes "next row by id" is always the
        # reply, so an unpaired user row would incorrectly latch onto
        # whatever unrelated message comes next. Log a placeholder instead.
        if not reply_logged:
            remember("assistant", "[interrupted]")


if __name__ == "__main__":
    import sys

    prompt = " ".join(sys.argv[1:]) or "Summarize the memory tiers configured for this workspace."
    print(query_memory_system(prompt))
