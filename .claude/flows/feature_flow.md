# Feature Workflow: Example Prompts

One feature, task to PR. Replace `<date>` and `<feature>` with your own, e.g. `ai_context/2026-12-18_ladder_detection/`. The conventions in `.claude/rules/ai_context.md` apply.

## 1. Draft the task

```
Draft ai_context/<date>_<feature>/task.md following .claude/templates/task.md. The feature: <what you want and why>.
```

Answer its questions, then review `task.md` yourself. Correct any wrong Assumptions.

## 2. Research the current system

```
Read ai_context/<date>_<feature>/task.md and write ai_context/<date>_<feature>/research.md following .claude/templates/research.md.
```

Review `research.md` yourself. Check the facts before design.

## 3. Write the design doc

```
[skill codebase-design] Read ai_context/<date>_<feature>/task.md and ai_context/<date>_<feature>/research.md, then write ai_context/<date>_<feature>/design.md following .claude/templates/design.md.
```

## 4. Validate the design

Review `ai_context/<date>_<feature>/design.md` yourself. Optional stress test, which also records ADRs and glossary terms:

```
[skill grill-with-docs] ai_context/<date>_<feature>/design.md
```

## 5. Break into phases

```
Split ai_context/<date>_<feature>/design.md into phases, one ai_context/<date>_<feature>/plan-phase-<N>.md each, following .claude/templates/plan-phase.md.
```

Review the plans before implementing.

## 6. Implement and review one phase

```
[skill implement] ai_context/<date>_<feature>/design.md ai_context/<date>_<feature>/plan-phase-<N>.md
```

Repeat step 6 for each phase. Every phase commits to the same branch.

To implement the remaining phases in one go, run this instead. It moves to the next phase while each review is clean, and stops after the first phase whose review raises anything.

```
[skill implement-phases] ai_context/<date>_<feature>/plan-phase-<N>.md
```

## 7. PR

```
[skill create-pr-desc] Write the PR description for this branch. Requirements and deliverables are in every ai_context/<date>_<feature>/plan-phase-<N>.md.
```

## 8. Retro

```
[skill retro] Review the implement session of every phase in ai_context/<date>_<feature>/.
```

## 9. Close the feature

```
[skill domain-modeling] Move any decision in ai_context/<date>_<feature>/design.md that is hard to reverse, surprising, and a real trade-off into docs/adr/, and any new domain terms into docs/agents/GLOSSARY.md.
```

Then delete or archive `ai_context/<date>_<feature>/`. Code, tests, ADRs, and the glossary are what stay.
