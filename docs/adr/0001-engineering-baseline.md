# 0001 — Engineering baseline

Date: 2026-12-06

## Context

The repository began as a research workspace: 4,616 tracked files, roughly 0.82 GB,
with per-cohort aggregates of 35–45 MB, a tracked built site, and absolute local paths
in some result files. It has no lint, type or coverage gate, and the working branch
was eight commits ahead of `main`. History contains the frozen measurement cohorts and
two published tags.

## Decision

1. Keep the unpublished commits. Work continues from the current head; `main` moves
   forward by merge, not by rewriting.
2. No history rewrite. Remove large generated data forward with `git rm --cached`
   (files stay on disk and in history), rather than rewriting commits with
   `git filter-repo`, so tags and public commit SHAs keep working.
3. Frozen cohorts (`results/v0.1` … `v0.4`) are evidence. Relocate them, never edit
   them; `results/cohorts.json` records counts and hashes.
4. Nothing above 20 MB is committed; tracked repository budget is under 300 MB.
5. One phase per branch and pull request; a phase lands only with green CI.
6. Tooling: ruff for lint and format, pyright in advisory mode until its baseline
   error count reaches zero, coverage ratcheted from the measured baseline.

## Consequences

Easier: reviewable history, reversible phases, a repository small enough to clone
quickly, and release assets that survive future cleanups.

Harder: readers must fetch cohorts from release assets; the publication audit must
follow `results/cohorts.json` instead of globbing `results/*`; the pyright gate stays
advisory until existing errors are paid down.

Revisit: the 20 MB ceiling and the coverage floor once the measured baseline changes,
and the pyright advisory status once the error count is zero.
