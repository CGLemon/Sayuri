---
name: run-experiments
description: "Run and analyze the experiments in a round-<N>.md file, or in every planned round of a study directory, and log every run to results.tsv."
disable-model-invocation: true
---

Run and analyze every experiment in the `round-<N>.md` file the user passes. Its directory, `ai_context/<date>_<topic>/`, also holds `question.md` and `results.tsv`. `<topic>` is the directory name without the date.

If the user passes that directory instead, run every **planned** round: each `round-<N>.md` whose experiment IDs have no row in `results.tsv`. Do sections 1 to 3 for each planned round in ascending `<N>`, going straight from one round to the next, then section 4 once.

## 1. Prepare

1. Read `question.md` and the round file. Note the metric and the code that computes it, the time per run, the Experiments table, and the seeds in the Analysis plan.
2. Check that the git working tree is clean. If it is not, stop and ask the user, because step 2 resets it.
3. Find the baseline, a commit and a command, from the latest experiment adopted in an earlier round's Decision: its tag is the commit, and its rows in `results.tsv` hold the command. If none was adopted, use the Baseline in `question.md`, or the current commit when that Baseline names only a configuration.
4. Point branch `exp/<topic>` at the baseline commit: create it there, or check it out and `git reset --hard` to the baseline.
5. If `results.tsv` does not exist, create it with the header row from `.claude/templates/results.md`. Create `logs/` beside it.

Done when `exp/<topic>` is checked out at the baseline commit and `results.tsv` exists.

## 2. Run every experiment

Go through the Experiments table in order, baseline first. For each row:

1. Make the change in its "Change from baseline" column and commit it. A change that is only a command-line flag or config argument needs no commit: use the baseline commit and add the change to the baseline command.
2. Tag the commit `exp/<topic>/<id>`.
3. When the command runs the engine, rebuild it at this commit, because the build directory still holds the binary of the previous row: `cmake --build build -j`, or the build directory the command uses. Re-run the configure step first if `.cc` or `.cu` files were added or removed since the last build.
4. For each seed, run with a time limit of twice the time per run and the output redirected to a log:
   `timeout <limit> <command> > ai_context/<date>_<topic>/logs/<id>-s<seed>.log 2>&1`
   Start runs longer than a few minutes in the background, and wait for each to finish.
5. Read the metric with `grep` or `tail` on the log, keeping the rest of the log out of context.
6. Append one row per run to `results.tsv` as soon as the run ends.
7. `git reset --hard` to the baseline commit. The tag keeps the experiment's commit.

A run **fails** when the build breaks, its log has no metric, or `timeout` stopped it. Read the last 50 lines of the build output or the log for the cause:

- A slip in the experiment's own change, such as a typo or a compile error: fix it, amend the commit, move the tag with `git tag -f`, and rerun. After 3 failed attempts, handle it as below.
- Anything else: log the run with status `crash`, put the cause in its description, and go on to the next run.

Guardrails for the whole round:

- Leave the metric code, data split, and evaluation exactly as `question.md` describes, and use only the dependencies already installed. Skip an experiment that needs either changed, and report it.
- Leave out the `two-axis-review` step of `docs/agents/WORKFLOW.md` for experiment commits. An adopted change gets that review when it ships through the feature flow.
- Run only the rows in the table. Record new ideas for the report.
- Keep going until the round is finished, without asking whether to continue.

Done when every row has one `results.tsv` line per seed.

## 3. Analyze

Fill Results, Checks, Decision, and Next in the round file from its rows in `results.tsv`, following the Rules in `.claude/templates/round.md`.

- A problem found in Checks makes the Decision rerun, with the problem as its reason.
- When the Decision is rerun, skip the remaining rounds and go to section 4, because their baseline depends on this Decision.
- When Next is "Answer reached", the remaining rounds still run, because the user planned them.

Done when the four sections are filled.

## 4. Report

Tell the user:

- Each round's lines in `results.tsv` and its Decision.
- Each planned round that a rerun Decision kept from running.
- Each round left out because `results.tsv` holds only some of its runs.
- Each crashed or skipped run, with its cause.
- New experiment ideas that came up.
