# task.md template

task.md answers what the user needs and why. How to implement belongs in design.md.

## Rules

- Keep it concise (1-2 pages).
- Line test: if the implementation can change without changing externally visible behavior, the line belongs in design.md. This covers internal class/function names, library or framework choices, step-by-step implementation details, and execution plans.
- Questions: ask at most 3, all together in one message. Ask only when the choice significantly impacts scope or user experience, has multiple reasonable interpretations, and has no reasonable default. Prioritize scope > security/privacy > user experience > technical details. For everything else, make an informed guess and record it under Assumptions. For task.md, this replaces asking whenever something is uncertain.

## Template

```markdown
# Task: <feature>

## Goal

<The desired result, from the user's perspective.>

## Why

<1-2 sentences on the problem. What problem does this solve?>

## Out of scope

<What this feature will not do.>

## Acceptance

<Given/When/Then scenarios or measurable outcomes, each verifiable without implementation details.>

## Assumptions

<Reasonable defaults chosen where the request was silent.>

## Pointers

<Exact paths, package names, repository names, and URLs.>
```
