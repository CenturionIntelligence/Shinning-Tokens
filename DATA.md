# Data and cohorts

This repository tracks code, tests, docs and the *evidence* for each tokenizer
measurement cohort. It does not track bulk generated payloads: those live in Git
history before the 2026-12-06 migration, in `results/cohorts.json` as hashes, and
as release assets.

## What is tracked

| Path | What it is |
|---|---|
| `results/cohorts.json` | Manifest: version, sizes, SHA-256 of the decompressed hub, observation/profile/pair counts |
| `results/v*/hub.json.gz` | Deterministic gzip of each frozen cohort aggregate (`io.read_json` reads it directly) |
| `results/v*/verification*.json` | Audit records, including `base_hub_sha256` links between cohorts |
| `benchmarks/catalog.json`, `benchmarks/languages.json` | Frozen corpus definition and language list |
| `benchmarks/*/manifest.json`, `file-index.jsonl.gz`, `edit-index.jsonl.gz` | Index records for the code benchmarks |
| `site/data/**` (except generated payloads) | Committed application data: model-training results, code-study aggregates |
| `experiments/gemma-270m-colab/training-results/` | Evidence for the Gemma-270M pilots, plus the notebooks the comparison names |

## What is not tracked

These are regenerated or downloaded, and `.gitignore` covers every one:

- `results/v*/hub.json` — plain cohort aggregates (34.9-44.7 MB each)
- `results/v*/pairs.json`, `benchmarks/partitions/`, `site/data/text/`,
  `site/data/encodings/`, `site/data/observations.jsonl.gz`
- `experiments/gemma-270m-colab/v4_10_1/` — a duplicate notebook tree; only the
  single qwen25 notebook the comparison references stays in git
- `artifacts/`, `.cache/`, `.venv/`, `site/data/local` payloads

## Budgets

- Tracked repository after the migration: **193 MB** (was 819 MB).
- Nothing above **20 MB** may be tracked; `publication audit` fails above it.
- The tracked budget in `docs/ENGINEERING_PLAN.md` is < 220 MB.

## Restoring a cohort aggregate

The plain aggregates are release assets. To restore them:

```bash
python tools/fetch_cohorts.py --check     # report present/missing cohorts
python tools/fetch_cohorts.py            # download missing cohorts and verify SHA-256
python tools/fetch_cohorts.py --release v0.2.3
```

Each download is verified against the `hub_sha256` in `results/cohorts.json`
before it is written. A mismatch fails the command and leaves the workspace
untouched.

Regeneration workflows (`python -m tokenizer_lab.build-site`,
`publish_expanded`, `publish_references`, `verify`) read a plain aggregate when it
exists and otherwise fall back to the tracked `.json.gz`, so a fresh clone can
run the test suite and the site build without any download at all.
