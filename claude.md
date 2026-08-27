# Agent Workspace Guidelines

## Core Principles
1. **Simplicity First:** Implement the minimal deterministic solution before adding complexity.
2. **Deterministic Tooling:** Prefer native CLI tools (`grep`, `find`, `git`) over opaque custom scripts.
3. **Context Economy:** Keep working memory concise. Do not dump complete file contents into scratchpads.

## Memory Architecture
- **Global Memory (`./memory/global/`):** Read-only conventions, architecture patterns, and shared rules.
- **Dynamic Memory (`./memory/lessons.md`):** Append-only repository corrections and verified patterns.
- **Working Scratchpad (`./memory/scratchpad.md`):** Ephemeral execution state during the current session.

## Operational Rules
- Read `./memory/index.md` before initiating major multi-step refactors or tool calls.
- Verify file state using Git or cryptographic hashes before committing memory updates to prevent race conditions.
- When an execution error or tool failure occurs, record the root cause and deterministic fix in `./memory/lessons.md`.
- Never modify files inside `./memory/global/` directly during in-band execution sessions.