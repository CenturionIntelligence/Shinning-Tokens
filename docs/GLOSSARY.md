# Glossary

Terms as used by the code, results and reports.

| Term | Meaning |
|---|---|
| **Profile** | One tokenizer configuration under measurement, identified by a stable id in `configs/registry.json` (for example `gemma4` or `qwen3`). |
| **Alias** | A second id for an identical tokenizer. Aliases are merged only when the full pipeline is identical (same special ids, same processing policy). |
| **Cohort** | A frozen set of results produced by one measurement protocol version and catalogued in `results/cohorts.json` (`v0.1` … `v0.4`). |
| **Protocol** | The measurement rules a cohort follows, currently `intrinsic-v0.2`. |
| **Partition** | One dataset/language slice of the benchmark (for example FLORES dev, one language). A profile is measured per partition. |
| **Input** | One text sample that every profile tokenizes. Totals are per profile. |
| **Observation** | One measurement of one input by one profile. Totals accumulate across cohorts. |
| **Checkpoint** | Per-document evidence kept locally for audit; never committed. |
| **Vocabulary pair** | One of the comparative vocabulary analyses between two profiles. |
| **BPB** | Bits per byte — the training-study metric. Reported per corpus scoring convention (original bytes or NFC text). |
| **NFC scoring** | Results computed on NFC-normalized text; labelled separately and never merged with original-byte scores. |
| **Intrinsic study** | The tokenizer-only benchmark (no model training). |
| **Training pilot** | A 20-minute Gemma-270M run on one TPU v5e-1 comparing vocabulary tables. |
| **Starter** | A platform-specific ZIP containing the interpreter, the UI and saved aggregates but zero tokenizer or corpus payloads. |
| **Explorer** | The static site in `site/` that reads `site/data/`. |
| **Source archive** | The curated `tokenizer-lab-<version>-source.tar.gz` release asset: code, docs, configs and aggregates, no payloads. |
| **Cohort manifest** | `results/cohorts.json`; names each cohort, its counts, its shippable gzip and the SHA-256 of the decompressed JSON. |
| **Offline kit** | A prepared directory that runs with `TOKENIZER_LAB_OFFLINE=1` and no network. |
