# flow.md template

flow.md answers which step of the feature flow is next. What each step does lives in the Steps file.

## Rules

- Step numbers match the Steps file.
- Copy the "Every session" section unchanged.

## Template

```markdown
# Flow: <name>

Steps: .claude/flows/feature_flow.md

Marks: `[ ]` to do, `[~]` waiting for the user's review, `[x]` approved by the user.

- [ ] 1. task.md
- [ ] 2. research.md
- [ ] 3. design.md
- [ ] 4. validate design.md (user runs)
- [ ] 5. plan-phase-<N>.md, one per phase
- [ ] 6. phase 1: implement (user runs)
- [ ] 7. pr_desc.txt
- [ ] 8. retro (user runs)
- [ ] 9. close: docs/adr/, docs/agents/GLOSSARY.md (user deletes or archives this directory)

## Every session

1. Current step: the first one not marked `[x]`.
2. Marked `[~]`: ask the user for the review result. On approval, mark it `[x]` and take the next step.
3. Marked `[ ]`: read that step in the Steps file.
   - Line says "user runs": show its prompt as a slash command with this directory's paths. `[skill implement] <paths>` becomes `/implement <paths>`.
   - Otherwise: run its prompt. In this directory, create only the file the line names.
4. Mark the step `[~]`, report what the Steps file asks the user to review, and stop.
5. Repeats: after a group's last step is approved, apply the Steps file's repeat rule. If another phase is due, insert the group's lines for it.

A request for a later step: name the steps it would skip and ask before starting.
```
