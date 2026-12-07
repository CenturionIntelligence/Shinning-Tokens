## What and why

<!-- One or two sentences. What changes, and why it matters. -->

## Evidence

- One concrete before/after number, link, or command output:
- Cohorts/versions touched (frozen `results/v0.1`–`v0.4` must not be edited):
- New inputs: source, revision, SHA-256, licence:

## Checks

- [ ] `make check` passes locally (lint, types, tests, source audit)
- [ ] New or changed behaviour has a test, or the reason it cannot
- [ ] Data/large files: nothing new above 20 MB; assets go to Releases
- [ ] Docs updated (ARCHITECTURE, DATA_CARD, CHANGELOG) where behaviour changed
- [ ] Skips reported as skips, never as passes

## Review (reviewer)

- [ ] One concern only; the scope matches the description
- [ ] `make check` green on this head (or CI green) and any skip is explained
- [ ] No edits to frozen cohorts/results and no new file above 20 MB
