#!/usr/bin/env python3
"""
dreaming_memory_consolidator.py
Asynchronous batch memory consolidation ("Dreaming") for agent transcript analysis.

Automated counterpart to memory/skills/transcript_evaluator.md: that file documents
the role/protocol for an inline or manual pass; this script runs the same analysis
out-of-band by calling the Anthropic API directly against a batch of transcripts.

Requires ANTHROPIC_API_KEY in the environment. Not run automatically — invoke
explicitly once ./.agent_transcripts actually contains transcripts to analyze.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List
from anthropic import Anthropic

# Configuration
TRANSCRIPTS_DIR = Path("./.agent_transcripts")
MEMORY_DIR = Path("./memory")
DIFF_OUTPUT_PATH = Path("./memory_proposals.json")
MODEL_NAME = "claude-sonnet-5"

DREAMING_SYSTEM_PROMPT = """You are an offline memory consolidation agent.
Your responsibility is to analyze batches of execution transcripts from autonomous agent runs alongside the existing memory store files.

Objectives:
1. Identify failure patterns, invalid command patterns, or recurring corrections across multiple sessions.
2. Spot missing context, outdated directives, or ambiguities in existing memory files.
3. Generate structured modifications (ADD, MODIFY, DELETE) formatted as valid unified diffs for the targeted files.

Constraints:
- Only propose modifications supported by patterns appearing in 2 or more distinct session transcripts.
- Keep instructions direct, factual, and strictly technical.
- Output valid JSON only, following the schema provided."""


def load_memory_store(memory_path: Path) -> Dict[str, str]:
    """Reads all markdown files from the memory directory."""
    store = {}
    if not memory_path.exists():
        return store

    for file_path in memory_path.rglob("*.md"):
        relative_key = str(file_path.relative_to(memory_path))
        try:
            store[relative_key] = file_path.read_text(encoding="utf-8")
        except Exception as e:
            print(f"Warning: Failed to read memory file {file_path}: {e}", file=sys.stderr)
    return store


def load_transcripts(transcripts_path: Path, max_sessions: int = 15) -> List[Dict[str, str]]:
    """Loads agent conversation logs/transcripts from disk."""
    transcripts = []
    if not transcripts_path.exists():
        print(f"Directory not found: {transcripts_path}", file=sys.stderr)
        return transcripts

    # Search for json, txt, or log transcripts
    transcript_files = sorted(
        [f for f in transcripts_path.iterdir() if f.suffix in {".json", ".txt", ".log", ".md"}],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )

    for file_path in transcript_files[:max_sessions]:
        try:
            content = file_path.read_text(encoding="utf-8")
            transcripts.append({
                "session_id": file_path.stem,
                "content": content
            })
        except Exception as e:
            print(f"Warning: Failed to read transcript {file_path}: {e}", file=sys.stderr)
    return transcripts


def build_evaluation_payload(memory_store: Dict[str, str], transcripts: List[Dict[str, str]]) -> str:
    """Formats the system inputs into an evaluation message."""
    payload = {
        "current_memory_store": memory_store,
        "session_transcripts": transcripts,
        "output_format": {
            "proposals": [
                {
                    "target_file": "path/relative/to/memory/dir.md",
                    "action": "ADD | MODIFY | DELETE",
                    "reasoning": "Direct explanation citing specific session IDs",
                    "unified_diff": "--- a/path\n+++ b/path\n@@ ... @@"
                }
            ]
        }
    }
    return json.dumps(payload, indent=2)


def run_dreaming_consolidation():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    print("Loading memory store and session transcripts...")
    memory_store = load_memory_store(MEMORY_DIR)
    transcripts = load_transcripts(TRANSCRIPTS_DIR)

    if not transcripts:
        print(f"No transcripts found in {TRANSCRIPTS_DIR}. Aborting run.")
        return

    print(f"Loaded {len(memory_store)} memory files and {len(transcripts)} session transcripts.")
    print("Initiating Dreaming pass with LLM...")

    client = Anthropic(api_key=api_key)
    user_payload = build_evaluation_payload(memory_store, transcripts)

    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=4096,
        system=DREAMING_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    "Analyze the provided transcripts and memory files. "
                    "Generate proposed memory modifications strictly as JSON.\n\n"
                    f"{user_payload}"
                )
            }
        ]
    )

    raw_output = response.content[0].text.strip()

    # Clean markdown json tags if present
    if raw_output.startswith("```json"):
        raw_output = raw_output[7:]
    if raw_output.endswith("```"):
        raw_output = raw_output[:-3]
    raw_output = raw_output.strip()

    try:
        parsed_proposals = json.loads(raw_output)
        DIFF_OUTPUT_PATH.write_text(json.dumps(parsed_proposals, indent=2), encoding="utf-8")
        print(f"Consolidation complete. Proposals saved to {DIFF_OUTPUT_PATH}")
    except json.JSONDecodeError:
        print("Model output was not valid JSON. Saving raw output to proposals file.", file=sys.stderr)
        DIFF_OUTPUT_PATH.write_text(raw_output, encoding="utf-8")


if __name__ == "__main__":
    run_dreaming_consolidation()
