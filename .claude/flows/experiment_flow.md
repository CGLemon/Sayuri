# Experiment Workflow: Example Prompts

One study, question to answer. Replace `<date>` and `<topic>` with your own, e.g. `ai_context/2026-11-26_lr_warmup/`. The conventions in `.claude/rules/ai_context.md` apply.

## 1. Draft the question

```
Draft ai_context/<date>_<topic>/question.md following .claude/templates/question.md. The question: <what you want to find out and why>.
```

Answer its questions, then review `question.md` yourself. Check Metric and Baseline, because every later result depends on them.

## 2. Research what is known

```
Read ai_context/<date>_<topic>/question.md and write ai_context/<date>_<topic>/research.md following .claude/templates/research.md. Cover the code that computes the metric, the baseline setup, and the past results listed under Pointers.
```

Review `research.md` yourself.

## 3. Plan round N

```
Read ai_context/<date>_<topic>/question.md, research.md, and every earlier round-*.md, then write ai_context/<date>_<topic>/round-<N>.md following .claude/templates/round.md. Fill Goal through Analysis plan only.
```

Review the predictions and the analysis plan before running.

## 4. Run and analyze round N

```
[skill run-experiments] ai_context/<date>_<topic>/round-<N>.md
```

It runs the experiments, then fills Results, Checks, Decision, and Next in `round-<N>.md`.

To run several rounds in one go, repeat step 3 for each round first, then pass the directory `ai_context/<date>_<topic>/` instead of a round file. Each round is analyzed before the next one starts, so a change adopted in one round is the baseline of the next.

Review each Decision yourself, in round order. Repeat steps 3-4 until Next says "Answer reached" or the Budget in question.md runs out.

## 5. Report

```
Read ai_context/<date>_<topic>/question.md, every round-*.md, and results.tsv, then write ai_context/<date>_<topic>/report.md following .claude/templates/report.md.
```

## 6. Close the study

Move `report.md` and `results.tsv` to `docs/experiments/<date>_<topic>/`, and replace the machine-specific absolute paths in them with placeholders such as `<tmp>`, because that directory is tracked. To ship an adopted change, start `.claude/flows/feature_flow.md` step 1 with `report.md` as input.

```
[skill domain-modeling] Move any decision in docs/experiments/<date>_<topic>/report.md that is hard to reverse, surprising, and a real trade-off into docs/adr/, and any new domain terms into docs/agents/GLOSSARY.md.
```

Then delete or archive `ai_context/<date>_<topic>/`.
