---
name: start-flow
description: Start a feature or experiment flow by creating `ai_context/<date>_<name>/flow.md`. Use when the user begins a new feature or study, or when an `ai_context/` directory has no `flow.md`.
---

Start a flow: create the `flow.md` that tells every later session which flow the directory follows and which step is next.

1. **Pick the flow.** Feature builds or changes code. Experiment answers a question with experiment runs. If the request fits both, ask the user. Done when the flow is one of the two.
2. **Pick the directory.** Use the `ai_context/` directory the user named. Otherwise create `ai_context/<today as YYYY-MM-DD>_<name>/`, with `<name>` in snake_case taken from the request. Done when the directory exists.
3. **Write `flow.md`** there, following `.claude/templates/flow.md`. If the directory already holds working docs, mark each step whose output exists `[~]` and ask the user which ones are approved. Done when `flow.md` holds one step list.
4. **Run the flow.** Follow the "Every session" section of the new `flow.md`.
