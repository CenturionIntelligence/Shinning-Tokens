# Engineering plan: from research repository to maintained codebase

Status: active. Owner: project manager. Audience: any agent or human implementing a phase.
Board: Centurion portal project `Shinning-Tokens` (`prj_233c4eb3ccd7870410fc971809a71f01`).
Chat room: `Shinning_Tokens_Stage`.

## Progress (2026-12-06)

| Phase | State |
|---|---|
| 1 — Format baseline and CI gates | Merged as PR #1 (ruff format baseline, `ci.yml`, advisory pyright, coverage ratchet) |
| 2 — Data and cohort migration | Part 1 merged as PR #2 (`results/cohorts.json`, gzipped aggregates); removal of tracked payloads still open |
| 3 — Package restructure | Open |
| 4 — Documentation and release process | Started on this branch: docs index, architecture, glossary, data card, onboarding, ADRs |
| 5 — Security and portal integration | Open |


## 0. How to use this document

Each phase is a self-contained unit of work with an owner role, explicit file paths,
commands and acceptance criteria. Work one phase per branch and one pull request.
Do not start a phase until the previous phase's acceptance checks pass on `main`.
Post a one-paragraph status in the project chat room when a phase starts and when it merges.

## 1. Decisions (recorded 2026-12-06)

1. Branch base: work continues from the current head `226a59a`
   (`feature/BMP-0001-added_more_detail`), which is 8 commits ahead of `origin/main`.
   The unpublished commits stay; `main` is moved forward by merging, not by rewriting.
2. No history rewrite. The repository keeps its history and tags. Large generated
   data is removed forward (`git rm --cached`), never by rewriting commits.
3. Frozen measurement cohorts (`results/v0.1`…`v0.4`, `results/code-*`) are evidence:
   never edit their contents, only their storage location.
4. Nothing above 20 MB is committed; the tracked repository budget is < 300 MB.
5. Every phase ends with a green CI run on the pull request.

## 2. Measured baseline (2026-12-06)

| Fact | Value |
|---|---|
| Tracked files / bytes | 4,616 files, 819 MB |
| `.git` directory | 338 MB |
| GitHub repository size | 323 MB, public |
| Python source | `src/tokenizer_lab/`, 33 flat modules, 4,815 LOC |
| Tests | 12 files, 1,332 LOC, 78 test functions, 121 collected, no `conftest.py` |
| CI today | `.github/workflows/tests.yml`: one Python 3.12 job, pytest + `node --check` + source audit |
| Portability CI | `portability.yml`, manual only, 4 runners |
| Lint / types / coverage | none configured |
| Largest tracked file | `results/v0.4/hub.json` 44.7 MB |
| Working tree | 7.3 GB (caches, assets, checkpoints — correctly gitignored) |

## 3. Target layout

```
src/tokenizer_lab/
  cli/            command dispatch only
  core/           io, runtime, adapters, engine, metrics, conversion, transport
  corpora/        corpus catalog, downloads, partitions
  studies/        codebench, code_scenarios, code_study, training_study, learning_scores
  publish/        publication, release, offline, verify
  server/         local UI server
tests/{unit,integration,fixtures}/  + tests/conftest.py
tools/{release,site,launchers}      packaging and launcher scripts
data/           gitignored build inputs and cohorts fetched by manifest
benchmarks/     definitions and indices only
site/           application assets; site/data/ generated output
docs/           guides + docs/adr/ + docs/DATA_CARD.md + docs/ARCHITECTURE.md
```

## 4. Phases

### Phase 1 — Format baseline and CI gates

Owner: `repo_engineer` with `qa_verifier`. Board tasks: "Python tooling baseline",
"CI pipeline". Branch: `chore/production-baseline` (already started, commit `b0311cb`).

Steps:
1. `uv sync --frozen --extra test --extra dev` (the `dev` extra already exists).
2. `uv run ruff format src tests` — expect a large mechanical diff. Commit alone,
   message `style: ruff format baseline`, no logic changes. Then flip
   `[tool.ruff.lint] ignore` to `[]` (E501 on) if the formatter resolved length.
3. `uv run ruff check src tests --fix`, then resolve the remainder by hand.
4. `uv run pyright` and record the error count in the PR. Keep the `types` job
   non-blocking (`continue-on-error: true`) until the count reaches zero, then gate it.
5. Replace `tests.yml` with `.github/workflows/ci.yml`: jobs `lint`, `format`,
   `types`, `test` (matrix 3.11/3.12/3.13, `-m "not integration"`), `docs`
   (`publication audit --source-only`), `build` (`uv build`, `twine check`,
   install wheel, `tokenizer-lab --help`). Set `permissions: {contents: read}`,
   `concurrency`, and `fetch-depth: 1`.
6. Add a nightly `integration` job: restore `.cache/assets` and `artifacts/tiktoken`
   keyed on `configs/registry.json`, run `-m integration`, fail if any integration
   test is skipped.

Acceptance: `make check` passes; CI green on the PR; format commit contains no
behaviour change; the wheel installs and the CLI starts from any directory.

### Phase 2 — Data and cohort migration

Owner: `data_curator`. Board task: "Git hygiene: stop tracking generated data".

Steps:
1. Write `results/cohorts.json`: `{ "version": "v0.4", "hub_sha256": "<decompressed>",
   "observations": n, "profiles": n, "assets": [{"name", "sha256", "url"}] }`.
   Convert each `results/v*/hub.json` (35–45 MB) to `hub.json.gz` — `io.read_json`
   already handles gzip (`src/tokenizer_lab/io.py:25`).
2. Update `src/tokenizer_lab/publication.py`: `source_paths()` must follow
   `cohorts.json` instead of globbing `results/v*/*.json` (line 31);
   the hub comparison at lines 166–167 must compare the decompressed hash;
   the audit file-size ceiling at lines 181/188 drops from 100 MiB to 20 MB.
3. `git rm -r --cached` the paths now covered by `.gitignore` (added in `b0311cb`):
   `benchmarks/partitions/`, `site/data/text/`, `site/data/encodings/`,
   `site/data/observations.jsonl.gz`, `results/v*/pairs.json`, and delete
   `experiments/gemma-270m-colab/v4_10_1/` (327 MB, half of it a byte-identical
   duplicate of `notebooks/`; its 7.6 MB notebooks embed a 7.6 MB source string).
4. Publish the removed bytes as GitHub Release assets tagged to `v0.2.3`, then
   add `tools/fetch_cohorts.py` (documented in `docs/REPRODUCE.md`) that downloads
   and verifies them by SHA-256. Add `DATA.md` pointing readers at the assets.
5. Rewrite `docs/REPRODUCE.md:51` (`results/v0.4/hub.json`) to the release-asset URL.

Acceptance: `git ls-files -z | xargs -0 du -cb | tail -1` ≤ 220 MB; no tracked file
above 20 MB; `make test` and `audit` pass on a fresh clone with no assets; every
cohort is still downloadable and hash-verified.

### Phase 3 — Package restructure

Owner: `repo_engineer`. Board task: "Repo audit and target structure" (restructure part).

Steps: split `src/tokenizer_lab/` into the subpackages in section 3, move release
tools to `tools/`, replace the `ROOT` heuristic (`src/tokenizer_lab/io.py:16-18`)
with an explicit data-root setting, and keep `tokenizer_lab.cli:main` working.
Do it in at least three PRs (core, studies, publish) so review stays tractable.

Acceptance: no import cycles; `uv run tokenizer-lab --help` works from a wheel
installed in a clean venv; test suite unchanged and green.

### Phase 4 — Documentation and release process

Owner: `docs_writer` and `release_manager`. Board tasks: "Documentation and
architecture pass", "Release engineering".

Steps: add `docs/README.md` (index), `docs/ARCHITECTURE.md`, `docs/GLOSSARY.md`,
`docs/DATA_CARD.md`, `docs/ONBOARDING.md`, `docs/adr/README.md` (start at 0001,
recording the decisions in section 1). Fix the stale claims listed in section 5.
Add `tools/release/bump.py` that updates `pyproject.toml`, `CITATION.cff`,
`CHANGELOG.md`, `uv.lock`, `src/tokenizer_lab/__init__.py`, `README.md` and
`docs/RELEASE.md` in one commit. Standardise tags to `v<version>`, delete the
malformed `0.2.3(More)` tag after recording its contents in the changelog, and add
a `release.yml` workflow gated on the full check suite.

Acceptance: a new contributor can clone, sync, launch and run the tests from the
onboarding page alone; `bump.py --check` is green at the tagged commit.

### Phase 5 — Security, dependencies and portal integration

Owner: `qa_verifier` and `data_curator`. Board tasks: "Dependency and security
hygiene", "Portal integration".

Steps: Dependabot for uv/GitHub Actions, `pip-audit` in CI, licence audit against
`THIRD_PARTY.md`, SBOM (`cyclonedx-py`), SHA-pinned actions, and a path-scrub check
that fails when absolute `/Users/` paths appear in tracked files (13 MB exist today
in `results/` and `benchmarks/`). Then define the run/dataset mapping for the
Centurion portal and add an ingestion script for result cohorts.

Acceptance: CI fails on a newly introduced absolute path or vulnerable dependency;
a result cohort appears as a portal dataset with versions and lineage.

## 5. Stale statements to correct (verified)

- `README.md:41` — claims the repository requires GitHub access while private.
- `README.md:11,15` — "10 runs"; actual is 11 (`experiments/gemma-270m-colab/training-results/README.md:3`).
- `src/tokenizer_lab/__init__.py:2` — `__version__ = "0.2.1"` vs `pyproject.toml:3` `0.2.3`.
- `docs/RELEASE.md:12-13` — starter/explorer ZIPs are not in `artifacts/releases/0.2.3/`.
- `docs/RELEASE.md:49-52` — private-repository preparation notes.
- `docs/RELEASE.md:50` — says tag `v0.2.3`; actual tags are `0.2.3` and `0.2.3(More)`.
- `CHANGELOG.md:3` — "publication candidate" for a shipped release.

## 6. Verification matrix

| Command | Proves |
|---|---|
| `make check` | lint, types, unit tests, source audit |
| `uv run pytest -q -m integration` | asset-dependent paths still work |
| `uv build && twine check dist/*` | packaging and metadata |
| `python -m tokenizer_lab.publish.publication audit --source-only` | release scope |
| `git ls-files -z \| xargs -0 du -cb \| tail -1` | repository size budget |

## 7. Risks and rollback

- Data removal breaks `publication.py`: land the manifest changes first, verify on a
  branch, and keep the removed bytes published as release assets before merging.
- Format baseline obscures review: one commit, mechanical only.
- CI red on unrelated PRs: introduce gates one job at a time, newest branch first.
- Rollback: each phase is one revertable merge; release assets are immutable, so no
  data is lost if a phase is reverted.

## 8. Ownership map

| Role | Phases | Portal tasks |
|---|---|---|
| `repo_engineer` | 1, 3 | Python tooling baseline; Repo audit; Branch and PR workflow |
| `qa_verifier` | 1, 5 | CI pipeline; Test strategy; Dependency and security hygiene |
| `data_curator` | 2, 5 | Git hygiene; Portal integration |
| `docs_writer` | 4 | Documentation and architecture pass |
| `release_manager` | 4 | Release engineering |
