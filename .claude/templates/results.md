# results.tsv template

results.tsv logs every run of the study, one row per run, including crashed runs. Plans and decisions live in round-<N>.md.

## Rules

- Separate columns with tabs, because commas break in descriptions.
- Append the row as soon as the run ends. A run without a row did not happen.
- A crashed run gets status `crash` and an empty metric.

## Template

```tsv
id	commit	seed	metric	status	description	command
```

- id: experiment ID from round-<N>.md, e.g. `r1-0`.
- commit: short git hash of the code that ran.
- seed: random seed or repeat number of the run, from the Analysis plan in round-<N>.md.
- metric: primary metric from question.md. Add one column per secondary metric.
- status: `ok` or `crash`.
- description: what this run changed, in a few words.
- command: the exact command that reproduces the run.
