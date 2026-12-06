# Architecture decision records

Decisions that shape the repository, in the order they were made. Each record is short:
context, decision, consequences.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-engineering-baseline.md) | Engineering baseline: keep history, remove data forward, 20 MB ceiling, one PR per phase | Accepted |

New records use the next number and follow this shape:

```markdown
# NNNN — Title

Date: YYYY-MM-DD

## Context
What forces the decision, with measured facts where possible.

## Decision
What we will do.

## Consequences
What becomes easier, what becomes harder, and what must be revisited.
```
