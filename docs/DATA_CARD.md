# Data card

What the published numbers are computed from, where the bytes live, and what the
numbers do not claim. See the [glossary](GLOSSARY.md) for term definitions.

## Corpora

Every profile is measured on the same inputs. Current protocol: `intrinsic-v0.2`,
867 partitions.

| Corpus | Inputs | Composition |
|---|---:|---|
| FineWeb mixture | 5,941 | 24 pinned language/script varieties |
| FLORES-200 dev | 203,388 | 204 varieties × 997 sentences |
| FLORES-200 devtest | 206,448 | 204 varieties × 1,012 sentences |
| MADLAD sample | 5,237 | 418 bounded clean-source configurations |
| Unicode, number and code diagnostics | 10,556 | 500 + 10,000 + 56 constructed cases |
| **Total per profile** | **431,570** | |

Sources are pinned per corpus in `benchmarks/*/manifest.json` and
`benchmarks/*/source-lock.json`. Original text payloads are never committed; the
compressed benchmark payloads are downloaded on demand and kept in gitignored
directories. Licences for bundled components are recorded in `licenses/` and
`THIRD_PARTY.md`.

## Cohorts

`results/cohorts.json` is the manifest. Sizes are the shipped aggregate; the hash is
over the decompressed JSON.

| Cohort | Profiles | Observations | Aggregate (gzip) |
|---|---:|---:|---:|
| v0.1 | 7 | 115,479 | 391 KB |
| v0.2 | 44 | 18,989,080 | 35 MB |
| v0.3 | 46 | 19,852,220 | 37 MB |
| v0.4 (current) | 54 | 23,304,780 | 45 MB |

Cohorts are frozen evidence. A new measurement run creates a new cohort; existing
cohorts are never edited, only relocated to release assets.

## Training pilots

The Gemma-270M vocabulary comparison is a separate study: 11 completed single-run
pilots (20 minutes each on one TPU v5e-1), recorded in
`experiments/gemma-270m-colab/training-results/`. Each run keeps its transformer
constant and swaps only the vocabulary table. Machine reports exist for Gemma 4 and
BLOOM; other rows come from supplied cell outputs and keep their displayed precision.

## What the numbers do not claim

- Single-run pilots are observations, not replicated effects; no confidence intervals
  are implied for the training comparison.
- NFC-normalized scores are labelled separately and never merged with original-byte
  scores.
- The realistic-code corpus is provisional; coverage and validation gaps are recorded
  in its report under `reports/`.
- Windows, Linux and Intel Mac native execution remains deferred; those starter kits
  are built and hash-checked but not natively exercised.
- MADLAD coverage is a bounded sample, not the full dataset.
- Token counts are tokenizer output, not model quality; no weight, prompt or generation
  data is stored in this repository.

## Access and retention

- Measurement results: public in git (aggregates only) and as release assets.
- Tokenizer assets and corpus payloads: downloaded on demand, gitignored, never
  redistributed by this repository.
- Checkpoints: local audit evidence, never committed.
- Removed data from earlier releases: preserved as tagged release assets with SHA-256
  manifests.
