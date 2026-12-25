# Working docs in ai_context/

- Working docs for one feature or study live in `ai_context/<date>_<name>/` (gitignored).
- `flow.md` in that directory records which flow it follows and which step is next. Read it before any work on that feature or study, and follow it. If it is missing, call the Skill tool with `start-flow`.
- Each document in `ai_context/` owns one question and follows its template in `.claude/templates/`. Reference another document instead of restating it.
- `[skill <name>]` at the start of a prompt names the skill that step uses.
- Step-by-step prompts live in `.claude/flows/`: `feature_flow.md` for features, `experiment_flow.md` for experiments.
