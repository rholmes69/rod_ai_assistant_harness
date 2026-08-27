"""
test_agent_memory.py
Plain assert-based checks for agent_memory.py (no pytest dependency).
Run: python test_agent_memory.py
"""

import sys

import agent_memory as am


def test_ollama_reachable():
    import requests
    resp = requests.get(f"{am.OLLAMA_HOST}/api/tags", timeout=8)
    resp.raise_for_status()
    names = [m["name"] for m in resp.json().get("models", [])]
    assert am.OLLAMA_MODEL in names, f"{am.OLLAMA_MODEL} not found in {names}"


def test_qwen_basic_completion():
    answer = am.ask_qwen("Reply with exactly one word: OK")
    assert "OK" in answer.upper(), f"unexpected response: {answer!r}"


def test_db_schema_and_roundtrip():
    am.ensure_schema()
    entry_id = am.remember("test", "roundtrip-check")
    rows = am.recall(limit=5)
    assert any(r[0] == entry_id and r[2] == "roundtrip-check" for r in rows), (
        f"inserted row {entry_id} not found in recall(): {rows}"
    )
    # cleanup so test runs don't accumulate junk rows
    with am.get_connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM memory_entries WHERE id = %s", (entry_id,))
        conn.commit()


def test_end_to_end_memory_grounded_answer():
    """Confirms Qwen's answer is actually grounded in ./memory/claude.md content,
    and that the exchange gets logged to agentmemory_db."""
    before = am.recall(limit=1)
    before_max_id = before[-1][0] if before else 0

    answer = am.query_memory_system(
        "According to the workspace's operational rules, is ./memory/global/ "
        "editable directly during in-band execution sessions? Answer yes or no "
        "and quote the rule."
    )
    assert "no" in answer.lower(), f"expected a 'no' grounded in policy, got: {answer!r}"

    after = am.recall(limit=5)
    new_ids = [r[0] for r in after if r[0] > before_max_id]
    assert len(new_ids) >= 2, f"expected 2 new logged turns (user+assistant), got {new_ids}"


def test_history_recall_influences_answer():
    """Confirms query_memory_system() actually feeds recall() history back to
    Qwen, not just the markdown context (a real cross-turn memory check)."""
    am.query_memory_system("My favorite database is PostgreSQL. Remember that.")
    answer = am.query_memory_system("What is my favorite database? Answer in exactly one word.")
    assert "postgres" in answer.lower(), f"expected an answer grounded in prior turn, got: {answer!r}"


TESTS = [
    test_ollama_reachable,
    test_qwen_basic_completion,
    test_db_schema_and_roundtrip,
    test_end_to_end_memory_grounded_answer,
    test_history_recall_influences_answer,
]


if __name__ == "__main__":
    failures = 0
    for test in TESTS:
        name = test.__name__
        try:
            test()
            print(f"PASS: {name}")
        except Exception as e:
            failures += 1
            print(f"FAIL: {name} -> {type(e).__name__}: {e}")

    print(f"\n{len(TESTS) - failures}/{len(TESTS)} passed")
    sys.exit(1 if failures else 0)
