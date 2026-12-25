# question.md template

question.md answers what the study must find out and how a result will be judged. How to test it belongs in round-<N>.md.

## Rules

- One question, narrow enough that experiments can make progress on it. Split a question that tests several changes at once, because their effects cannot be separated.
- Fix Metric and Baseline before the first run. Experiments must not modify the code that computes the metric.
- Questions: apply the Questions rule from .claude/templates/task.md to question.md.

## Template

```markdown
# Question: <topic>

## Question

<One question, e.g. "Does <change> lower <metric> on <dataset>?">

## Why

<1-2 sentences. What decision will the answer inform?>

## Metric

<Primary metric, which direction is better, and the read-only command or file that computes it. Secondary metrics and their limits, if any.>

## Baseline

<The configuration or commit the first round compares to.>

## Budget

<Time per run, and total compute or wall-clock time.>

## Out of scope

<What this study will not test.>

## Assumptions

<Reasonable defaults chosen where the request was silent.>

## Pointers

<Code paths, datasets, past experiment logs, and papers.>
```
