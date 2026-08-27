---
name: git_workflow
trigger_conditions: ["committing changes", "creating a branch", "opening a PR", "resolving merge conflicts"]
dependencies: ["git installed", "repo has a remote configured (for push/PR steps)"]
---

### Execution Protocol
1. Check current state: `git status` and `git branch --show-current`
2. If on the default branch and about to make changes, branch first: `git checkout -b <branch-name>`
3. Stage and commit deliberately: `git add <files>` then `git commit -m "<message>"` (never `-i`, never `--no-verify` unless explicitly told)
4. Before pushing, confirm the diff matches intent: `git diff origin/<branch>..HEAD`
5. Push and open a PR via `gh pr create` if the workflow calls for one

### Notes
- Prefer a new commit over amending an existing one unless asked.
- Never force-push or hard-reset without explicit confirmation — these are hard to reverse.
