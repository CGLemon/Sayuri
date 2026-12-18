---
name: implement-phases
description: "Implement plan phases in order, starting from a plan-phase-<N>.md, and move to the next phase while each review comes back clean."
disable-model-invocation: true
---

Implement the phases of one feature in order, starting from the `plan-phase-<N>.md` the user passes. Its directory, `ai_context/<date>_<feature>/`, also holds `design.md` and the other phase plans.

For each phase, in ascending `<N>`:

1. **Implement.** Follow `.claude/skills/implement/SKILL.md`, with `design.md` and this phase's plan as the markdown docs. Done when that skill's done criterion holds, or when it cannot be reached.
2. **Judge the review.** The phase is **clean** when `two-axis-review` reported zero findings on both axes: no violation, smell, judgement call, missing requirement, scope creep, or doubt. Done when the phase is recorded as clean or not, with each finding and how it was handled.
3. **Continue or stop.** Start the next phase when this phase is clean, its done criterion holds, and `plan-phase-<N+1>.md` exists. Otherwise stop. Done when the next phase has started or the run has stopped.

## flow.md

If the directory holds `flow.md`, mark the `phase <N>: implement` line of each finished phase `[~]`. For a phase with no such line, insert a copy of the previous phase's line after it, with the phase number changed. The user then reviews each phase in turn.

## Report

Tell the user, for each phase that ran:

- Its commits.
- Clean, or its findings and how each was handled.

Then state why the run stopped: every phase is done, phase `<N>` had findings, or phase `<N>` could not reach its done criterion.
