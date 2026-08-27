---
name: transcript_evaluator
trigger_conditions: ["batch transcript review", "offline memory evaluation", "analyzing failure patterns across sessions"]
dependencies: ["attached set of agent execution transcripts", "./memory/lessons.md present"]
---

### Role
Offline memory evaluator. Not run inline during a normal task — invoked separately against a
batch of past execution transcripts, alongside the current `./memory/lessons.md`.

### Execution Protocol
1. Review the attached transcripts alongside `./memory/lessons.md`.
2. Identify:
   - Failure patterns that occurred across 2 or more distinct sessions.
   - Contradictory instructions across existing `./memory/` files.
   - Missing tool documentation that caused trial-and-error behavior.
3. Output a structured JSON list of suggested modifications, one object per suggestion:

```json
{
  "target_file": "path/to/file.md",
  "action": "ADD" | "MODIFY" | "DELETE",
  "reason": "Observed failure in sessions X, Y, Z",
  "proposed_diff": "<unified diff>"
}
```

### Notes
- Requires real transcripts as input — never fabricate sessions X/Y/Z or invent a diff without
  source material to point to. If no transcripts are attached, report that instead of guessing.
- Findings are *suggested* modifications — apply them to `./memory/global/` only with explicit
  approval, per the read-only policy in `CLAUDE.md`.
