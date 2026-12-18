---
name: implement
description: "Implement a piece of work based on one or more markdown docs."
disable-model-invocation: true
---

Implement the work described by the user in the markdown docs.

If the user passes a GitHub issue number or link, read it with `gh issue view`, or from its github.com page when `gh` is not installed, and state its title before starting. If the reference is ambiguous, ask.

Before writing code, note the current commit (`git rev-parse HEAD`) as the fixed point for review.

Read `docs/agents/CODING_STANDARDS.md` before writing code, and follow it, along with each guide in the Where to Look table of `CLAUDE.md` whose row matches what you change.

Call the Skill tool with "tdd" where possible, at pre-agreed seams.

Rebuild with `cmake --build build -j` and run `./build/sayuri --mode test` regularly. At the end, run the Minimum Validation of `docs/agents/WORKFLOW.md` for every kind of file you changed.

Once done, run `pre-commit run --files <changed files>` on the C++ files you changed, then commit your work to the current branch.

Then call the Skill tool with "two-axis-review", passing the fixed point (not `HEAD`: the work is committed by now) and the markdown docs as the spec. Fix every issue it raises. A judgement call you disagree with stays as is; give the reason in your final report, which follows step 6 of `docs/agents/WORKFLOW.md`.

Done when the fixes are committed and the Minimum Validation passes.
