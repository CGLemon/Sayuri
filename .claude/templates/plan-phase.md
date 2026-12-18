# plan-phase-<N>.md template

plan-phase-<N>.md answers what one phase delivers and how to tell it is done. The approach lives in design.md.

## Rules

- Each phase leaves the build and tests passing, on top of the earlier phases.
- Write Objective in plain wording, with the Go and machine-learning terms of docs/agents/GLOSSARY.md.
- Keep it under 1 page. Reference design.md instead of restating it.

## Template

```markdown
# Phase <N>: <name>

## Objective

<What this phase achieves and why, in 1-3 sentences.>

## Expectation

<What a user or caller can observe after this phase that they could not before.>

## Scope

- In: <changes this phase makes>
- Out: <work left to later phases>

## Seams

<The interfaces where tests attach, taken from Architecture in design.md.>

## Done criteria

<Build and test commands that must pass: at least the Minimum Validation in docs/agents/WORKFLOW.md for the files this phase changes.>
```
