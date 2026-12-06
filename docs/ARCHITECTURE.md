# Architecture

Tokenizer Lab compares tokenizers on identical text and publishes the evidence. It is
a Python package (`src/tokenizer_lab`, installed as `tokenizer-lab`) plus a static
explorer (`site/`) and a data tree (`benchmarks/`, `results/`, `configs/`). It trains no
models, loads no weights, and needs no network once assets are cached.

## Entry points

- `tokenizer-lab <command>` — the CLI (`src/tokenizer_lab/cli.py`). Commands print
  structured evidence; see the [glossary](GLOSSARY.md) for terms used in output.
- `tokenizer-lab launch` / `serve` — a loopback-only local UI (`src/tokenizer_lab/server.py`)
  that serves `site/` and the on-demand asset endpoints.
- `tokenizer-lab build-site` — rebuilds `site/data/` from the latest completed cohort.

## Module groups

| Area | Modules | Responsibility |
|---|---|---|
| Core | `io`, `runtime`, `adapters`, `engine`, `metrics`, `conversion`, `transport` | Load a tokenizer, tokenise a corpus, measure counts, fidelity, throughput and memory |
| Corpora | `corpora`, `corpus_catalog`, `downloads`, `saved_examples` | Corpus preparation, pinned sources, selective asset downloads |
| Studies | `codebench`, `code_scenarios`, `code_study`, `training_study`, `learning_scores`, `vocabulary`, `expansion`, `transfer`, `pipeline` | The realistic-code study, the training pilots, vocabulary analysis and transfer mapping |
| Publishing | `publication`, `release`, `offline`, `verify`, `verify_expanded`, `publish_*` | Prepare releases, audit scope, build starter kits and the explorer |
| Server | `server` | Loopback HTTP UI; refuses non-loopback hosts and cross-origin requests |
| Legacy | `legacy` | Compatibility shims for earlier result formats |

`io.ROOT` anchors every path to the checkout, so run commands from the repository root.

## Data flow

1. **Prepare** — `benchmarks/catalog.json`, `benchmarks/languages.json` and
   `configs/registry.json` define corpora, languages and tokenizer profiles. Selective
   downloads land in `.cache/assets/` and `artifacts/tiktoken/`, never in git.
2. **Run** — the engine writes one result record per profile into `results/<cohort>/`
   plus per-partition observations and checkpoint evidence.
3. **Audit** — `verify`/`publication audit` check counts, hashes, coverage and scope.
4. **Package** — `publication` writes `artifacts/releases/<version>/` (source archive,
   starters, manifests, checksums, validation), which is then used for a GitHub Release.
5. **Build site** — `build-site` aggregates the current cohort into `site/data/`, which
   is what the static explorer reads.

## Storage contracts

- `results/cohorts.json` is the manifest of frozen cohorts. Each entry records the
  profile and observation counts, the shippable gzipped aggregate, and the SHA-256 of
  the decompressed JSON. Cohorts are evidence: relocate them, never edit them.
- Aggregates above the 20 MB ceiling ship as release assets, not as git objects.
- `artifacts/`, `.cache/`, `site/data/offline/`, `site/data/text/` and checkpoints are
  local-only by design; see `.gitignore`.
- Offline operation is selected with `TOKENIZER_LAB_OFFLINE=1` and `HF_HUB_OFFLINE=1`.

## Frontend

`site/` is plain HTML, CSS and ES modules — no framework and no build step. Data files
are JSON or gzipped JSON/JSONL under `site/data/`. The local server and the static
explorer share those files; the static site must never expose the loopback API.

## Tests

`tests/` holds unit tests plus asset-gated integration tests (markers `integration` and
`network`). A skipped integration test means the asset is missing, not that the path
passed. CI runs the unit set on every push and the integration set nightly.

## Extension points

- A new tokenizer profile: add it to `configs/registry.json`, then run the normal pipeline.
- A new corpus: add a catalog entry, a pinned source manifest, and a versioned cohort —
  never mutate a frozen one.
- A new study: add a module under the studies group and a report under `reports/`, and
  record the protocol in `docs/`.
