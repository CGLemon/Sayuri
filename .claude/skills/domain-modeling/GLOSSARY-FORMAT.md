# GLOSSARY.md Format

## Structure

```md
# Sayuri Glossary

{One or two sentence description of what this project is and why it exists.}

## Language

**Komi**:
{A one or two sentence description of the term}
_Avoid_: compensation

**Self-play game**:
A game the engine plays against itself to produce training data.
_Avoid_: training game

**Weights file**:
The file that stores a trained network's parameters for the engine to load.
_Avoid_: model file
```

## Rules

- **Be opinionated.** When multiple words exist for the same concept, pick the best one and list the others under `_Avoid_`.
- **Keep definitions tight.** One or two sentences max. Define what it IS, not what it does.
- **Only include terms specific to this project's context.** General programming concepts (timeouts, error types, utility patterns) don't belong even if the project uses them extensively. Before adding a term, ask: is this a concept unique to this context, or a general programming concept? Only the former belongs.
- **Group terms under subheadings** when natural clusters emerge (e.g. Go rules, search, network, training). If all terms belong to a single cohesive area, a flat list is fine.

## Location

One `docs/agents/GLOSSARY.md` covers the whole repo. If it does not exist, create it lazily when the first term is resolved.
