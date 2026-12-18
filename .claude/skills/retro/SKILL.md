---
name: retro
description: "Conduct a retrospective on a coding session."
disable-model-invocation: true
---

The user has asked for a **retrospective**. You are suggesting improvements to the coding agent's **environment** to improve future runs.

## Steps

1. Call the Skill tool with `writing-for-agents` for the writing style guide.

2. Read the primary sources for the session the user specifies. This may mean searching through session logs on this machine. If the user doesn't specify a session, default to the current one.

3. Look for candidates for improvement in these categories.

- **Navigation**: how easy was it for the agent to find the right files? Are there hidden dependencies between files? Would a **navigation pointer** make it easier? _Use when_ the session took a long time to find a piece of information.
- **Automated checks**: are there automated checks that could catch errors the agent made? Formatting, lint, compiler warnings, unitests, filesystem linters? Read the repo's own checks first (`.pre-commit-config.yaml`, the build, `./build/sayuri --mode test`, and a CI workflow if one exists), so a check that already exists but sits unwired or silently broken is the finding, not a reinvention. _Use when_ the agent made a mistake an automated check could have caught.
- **Coding standards**: should the **reviewer agent** be given a new rule to enforce? Should an existing rule be removed or clarified? Write each candidate as a `/add-coding-rule <what was wrong>` command the user can run: that skill decides whether the rule becomes a tool check or a line in `docs/agents/CODING_STANDARDS.md`. _Use when_ the reviewer agent failed to catch a mistake.
- **Always-loaded files**: are there instructions in `CLAUDE.md` (in the repo or the user's global scope, e.g. `~/.claude/CLAUDE.md`) or in `.claude/rules/` that should move to a guide in `docs/agents/`, a template, the flow, or an automated check instead? _Use when_ these files are particularly large.
- **Working docs**: did a doc in `ai_context/` go beyond its scope (e.g. design detail in `task.md`), or did a flow prompt lead the agent astray? Fix the template in `.claude/templates/` or the prompt in `.claude/flows/`. _Use when_ the user corrected a working doc or a flow step's output.
- **Tool economy**: did the agent make expensive tool calls that could be streamlined? Is there any custom tooling (CLI's, MCP's) that is particularly token-inefficient? _Use when_ the agent made an expensive tool call.
- **No-ops**: look for instructions in steering files that don't modify the agent's behavior. _Use when_ the steering files are large and unwieldy.
- **Information access**: look for opportunities to increase the agent's access to information. Teeing engine or training logs to a file, readonly access to third-party services. _Use when_ a crucial piece of information was not available to the agent.

4. Present these candidates to the user, in order of severity.

## Reference

### Implementation vs Review

Remember that all work goes through two stages: implementation and review. The implementation agent has the most **context pressure**. They are responsible for exploration, writing code, and debugging failures.

The review agent has the least context pressure - it receives a diff, so no exploration needed. It often does not need to write code or debug.

This means that the review agent should be responsible for imposing coding standards, not the implementation agent.

### Files

You have access to several files in the repo:

- `CLAUDE.md`: pushed to the context window of any agent working in this repo. It should be used incredibly sparingly, usually only for **navigation pointers** to other files.
- `.claude/rules/`: loaded into every session, like `CLAUDE.md`. Keep only conventions every task needs.
- `.claude/templates/`: one template per working doc in `ai_context/`. Its Rules set what belongs in that doc.
- `.claude/flows/`: step-by-step prompts the user copies. Not loaded automatically.
- `docs/agents/`: the guides that the Where to Look table of `CLAUDE.md` points to, such as `CODING_STANDARDS.md`. Each is read before editing the paths its row names, and by the Standards axis of `two-axis-review`.
- Docs: use docs as references files, pointed to by other files. Look for existing docs before writing new ones.
- Skills (`.claude/skills/`): use skills for docs (since their description goes into the agent's context window), or for user-invoked commands. Follow the advice in the `writing-for-agents` skill.
