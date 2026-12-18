# design.md template

design.md answers what should change. Focus on architecture and approach, not line-by-line implementation.

## Rules

- Use terms from docs/agents/GLOSSARY.md and respect docs/adr/.
- Open questions: only unknowns that can be answered later without changing the approach or the phase breakdown. Anything else, ask the user now instead of guessing.

## Template

```markdown
# Design: <feature>

## Current state

<What users see and can do today, grounded in research.md.>

## Desired end state

<What users will see and be able to do after the change.>

## Architecture

<Data flow, directory structure, and each module with its interface and seams.>

## Design questions

### <Question>

<Options, trade-offs, recommendation.>

## Resolved decisions

<Chosen approach, rationale, and why alternatives were set aside.>

## Risks

- <Risk> → <Mitigation>

## Open questions

<Unknowns that can be answered later without changing the approach or the phase breakdown.>
```
