# round-<N>.md template

round-<N>.md answers what one round of experiments tests, what it found, and what happens next. The question, metric, and starting baseline live in question.md.

## Rules

- One goal per round. Testing several changes at once hides which one caused the result.
- Write Goal through Analysis plan before the first run. Fill Results, Checks, Decision, and Next after the runs.
- Run the baseline first, with the same setup as the other runs.
- If Checks find a problem, fix it and rerun instead of deciding.
- Adopt a change only when it beats the baseline after accounting for run-to-run variance across seeds, and the gain outweighs the complexity it adds. Equal results from less code count as a gain. An adopted change becomes the baseline for the next round.

## Template

```markdown
# Round <N>: <goal>

## Goal

<What this round tests, in one sentence.>

## Variables

- Scientific: <variables whose effect this round measures>
- Nuisance: <variables re-tuned for each scientific value so the comparison is fair, or "None">
- Fixed: <everything else held constant, including seeds and data split>

## Experiments

| ID | Change from baseline | Prediction and reason |
| --- | --- | --- |
| r<N>-0 | None (baseline) | |

## Analysis plan

<Metrics to compare, seeds per setting (repeat numbers when the program takes no seed, as with the engine and `train.py`), how to treat crashed runs, and the result that leads to adopting the change.>

## Results

<Summary of this round's rows in results.tsv.>

## Checks

<Answer before deciding: Were nuisance variables tuned enough for a fair comparison? What fraction of runs crashed or diverged, and does that point to a bug? Do the training curves of the best runs show overfitting or optimization problems?>

## Decision

<Adopt, discard, or rerun, with the reason.>

## Next

<Goal for round <N+1>, or "Answer reached".>
```
