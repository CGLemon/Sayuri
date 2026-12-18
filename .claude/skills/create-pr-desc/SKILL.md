---
name: create-pr-desc
description: >
  Generate a concise, reviewer-friendly pull request description with three sections:
  Description, Changes Made, and Notes for Reviewers. Saves output as plain text in
  the feature's ai_context directory. Use this skill whenever the user asks to write, draft, generate,
  or prepare a PR description or changeset summary — even if they just say "write the PR",
  "describe this PR", or "summarize my changes for review". Also trigger when the user asks
  to update or regenerate an existing PR description.
---

# Create PR Description

Generate a short, high-signal pull request description and save it as plain text to `pr_desc.txt` in the feature's `ai_context/<date>_<feature>/` directory (this preserves markdown formatting when pasted into a pull request form).

## Workflow

1. **Gather context** — Read the sources below.
2. **Draft** — Fill in the output format.
3. **Self-review** — Drop any "Changes Made" bullet that doesn't trace to a requirement or deliverable.
4. **Save** — Write `pr_desc.txt` in the directory of the requirements doc the user passed. Without one, ask which `ai_context/<date>_<feature>/` directory to use.

## Input Sources

In priority order. Requirements and deliverables usually come from the `plan-phase-<N>.md` the user passes:

1. **Requirements** (functional only) — constrain what belongs in "Changes Made."
2. **Deliverables** — define the scope boundary.
3. **Code diff against the base branch** — the branch the user names, else the remote default branch from `git rev-parse --abbrev-ref origin/HEAD` (if that fails, ask). Extract behavior-affecting changes only.
4. **Commit messages** — supplementary.

## Output Format

```
### Description

<1–3 sentences: what this PR does and why>

<optional: one visual — diff-sketch, call tree, file tree, or pseudocode>

### Changes Made

- <3–10 flat bullets, one sentence each, starting with Added/Fixed/Updated/Removed/Replaced; file paths only where reviewers should look>

### Notes for Reviewers

<test commands in a bash block, or "Standard test suite covers these changes.">
```

---

## Style Guide

### Description

Explain purpose, not features. Mention prior behavior only if it clarifies the "why."

**Good:**
> Writes each self-play game to disk once at game end instead of after every move, so that self-play no longer stalls on disk I/O. Writing after every move was the bottleneck on slow disks.

**Bad** (restates the change list):
> This PR adds a game buffer. Key features include: in-memory move list, end-of-game flush, gzip option, a new CLI option, updated self-play loop, and tests.

#### Visual (optional)

Pick the smallest view that makes the key point clear. Skip it if it would only repeat the bullets.

| Show | Use |
|---|---|
| Logic or algorithm | `text` pseudocode |
| Runtime control flow | `text` call tree |
| File responsibility / broad refactor | `text` shallow file tree |
| What changed in an existing shape | `diff` of any of the above |

```diff
 play_game
-  for each move: play(move); write_game(game)
+  for each move: play(move)
+  write_game(game)     # once, at game end
```

---

## Common Mistakes to Avoid

- **Listing every file or trivial change** — Group related changes; skip formatting, import reordering, and non-behavioral refactors.
- **Nested bullets in Changes Made** — If you need sub-bullets, group better.
- **Design rationale or usage examples in Notes** — Notes are for validation only.

---

*Visual menu adapted from Dex Horthy's [`show-me`](https://github.com/humanlayer/skills/blob/main/plugins/show-me/skills/show-me/SKILL.md) skill (HumanLayer).*
