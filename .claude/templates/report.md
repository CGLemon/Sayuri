# report.md template

report.md answers the question in question.md with evidence from the rounds. It stays after ai_context/ is archived.

## Rules

- Answer with yes, no, a number, or "inconclusive" plus the experiment that would settle it.
- Cite every claim with the round file and the experiment IDs in results.tsv behind it.
- List discarded and crashed directions, so later studies do not repeat them.

## Template

```markdown
# Report: <topic>

## Answer

<Answer to the question in question.md.>

## Evidence

<Results behind the answer, each citing round-<N>.md and experiment IDs.>

## Adopted changes

<Changes to keep, each with its commit.>

## Ruled out

<Directions discarded or crashed, each with the reason.>
```
