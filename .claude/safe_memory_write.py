"""Concurrency-safe write for files under ./memory/.

Prevents multi-agent overwrites by requiring the caller to prove it last read
the current on-disk content (via its sha256) before a write is committed.

Usage:
    python safe_memory_write.py <file> <expected_sha256> <new_content_file>

Exit codes:
    0  write committed
    1  conflict detected (on-disk hash != expected_hash)
    2  bad usage (wrong argument count)
"""

import hashlib
import sys
from pathlib import Path


def compute_sha256(filepath):
    p = Path(filepath)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def verify_and_write(filepath, expected_hash, new_content):
    current_hash = compute_sha256(filepath)
    if current_hash != expected_hash:
        print(f"Conflict detected: Expected {expected_hash}, found {current_hash}")
        sys.exit(1)
    Path(filepath).write_text(new_content)
    print("Write committed successfully.")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"Usage: python {Path(sys.argv[0]).name} <file> <expected_sha256> <new_content_file>")
        sys.exit(2)
    verify_and_write(sys.argv[1], sys.argv[2], Path(sys.argv[3]).read_text())
