# Tokenizer training comparison — V4 series

Updated **27 November 2026**. **11 completed runs, 11 tokenizer variants, 0 missing results**.
Each completed run used approximately **1,200 seconds / 20 minutes on one TPU v5e-1**.
These are exploratory training results from one run per completed tokenizer, without independent replay.
Machine reports exist for Gemma 4 and BLOOM; the other nine completed rows come from user-supplied cell outputs and retain their displayed precision.

All variants keep the Gemma3_270M transformer: **100,326,016 backbone parameters**, width **640**, fresh random initialization and AdamW.
The tied vocabulary table changes size, so total parameters differ. This measures tokenizer plus vocabulary cost under a time budget; it does not isolate segmentation at fixed parameter count.
The frozen source corpus is approximately **256 MiB**, with 16 human languages and 6 programming/markup domains.
Evaluation uses the existing **16-language FineWiki macro BPB at 1,024-token context**, plus the in-mixture holdout.
These pilots are separate from the proposed competition's 30-minute budget and hidden FineWeb 2 evaluation.

## Training and quality

BPB is lower-is-better. Bytes/s includes repeated corpus exposure and is not unique data consumed.
**Qwen3, Qwen2.5-0.5B and MiniMax-M3 use NFC-normalized scoring bytes and are labelled separately from original-byte results.** Their BPB and bytes/s cannot be treated as measurements on identical original bytes without a common-text rescore.

| Tokenizer / notebook | Parameters | Updates | Scored tokens | Tokens/s | Scoring bytes/s | FineWiki BPB | In-mixture BPB | Evidence |
|---|---|---|---|---|---|---|---|---|
| [Gemma 3 V4](../gemma_270m_colab_v5e1_V4.ipynb) | 268,100,736 | 16,319 | 44,560,465 | 37,133.6 | 156,460.0 | 1.944411 | 1.540723 | [cell output](evidence/V4/cell-output.txt) |
| [Gemma 4 V4.1.1](../gemma_270m_colab_v5e1_V4_1_1.ipynb) | 268,100,096 | 15,340 | 42,052,321 | 35,043.4 | 147,479.6 | 1.963398 | 1.541087 | [machine report](evidence/V4.1.1-complete/result.json) |
| [o200k_base V4.2.2](../gemma_270m_colab_v5e1_V4_2_2.ipynb) | 228,327,936 | 20,404 | 66,591,013 | 55,491.1 | 246,717.8 | 1.825707 | 1.460350 | [cell output](evidence/V4.2.2/cell-output.txt) |
| [BLOOM V4.3.1](../gemma_270m_colab_v5e1_V4_3_1.ipynb) | 260,763,136 | 17,112 | 47,053,541 | 39,208.3 | 172,778.3 | 1.955738 | 1.543808 | [machine report](evidence/V4.3.1/result.json) |
| [Llama 3 V4.4.1](../gemma_270m_colab_v5e1_V4_4_1.ipynb) | 182,411,776 | 24,544 | 80,307,432 | 66,921.9 | 277,275.9 | 1.782555 | 1.431393 | [cell output](evidence/V4.4.1/cell-output.txt) |
| [Qwen3 V4.5.1](../gemma_270m_colab_v5e1_V4_5_1.ipynb) **NFC** | 197,396,096 | 23,115 | 75,557,854 | 62,961.3 | 250,442.8 | 1.824585 | 1.457129 | [cell output](evidence/V4.5.1/cell-output.txt) |
| [DeepSeek-V3-Base V4.6.1](../gemma_270m_colab_v5e1_V4_6_1.ipynb) | 182,769,536 | 24,477 | 80,105,111 | 66,754.1 | 277,853.6 | 1.786081 | 1.428672 | [cell output](evidence/V4.6.1/cell-output.txt) |
| [MiniMax-M3 V4.7.1](../gemma_270m_colab_v5e1_V4_7_1.ipynb) **NFC** | 228,366,976 | 20,401 | 66,584,124 | 55,485.1 | 241,418.8 | 1.841950 | 1.468182 | [cell output](evidence/V4.7.1/cell-output.txt) |
| [GLM-5.3 V4.8.1](../gemma_270m_colab_v5e1_V4_8_1.ipynb) | 199,435,776 | 22,985 | 75,025,662 | 62,518.9 | 254,400.4 | 1.831796 | 1.462520 | [cell output](evidence/V4.8.1/cell-output.txt) |
| [Kimi-K3 V4.9.1](../gemma_270m_colab_v5e1_V4_9_1.ipynb) | 205,185,536 | 22,419 | 73,282,161 | 61,066.9 | 246,741.3 | 1.828441 | 1.470891 | [cell output](evidence/V4.9.1/cell-output.txt) |
| [Qwen2.5-0.5B V4.10.1](../v4_10_1/Tokenizer_Lab_V4_10_1_notebooks/notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen25.ipynb) **NFC** | 197,393,536 | 17,604 | 83,012,293 | 69,173.3 | 275,025.9 | 1.808500 | 1.448310 | [cell output](evidence/V4.10.1/cell-output.txt) |

Llama 3 has the lowest **reported original-byte FineWiki BPB: 1.782555**. DeepSeek follows at **1.786081**, a difference of **0.003526 BPB**. That small gap is not evidence of a repeatable winner from one run. Llama 3 processes **1.77×** as many attributed original bytes/s as the Gemma 3 baseline, with **31.96% fewer parameters**. Different vocabulary cost, discovered batches and compilation overhead contribute to the observed result.

Within the NFC-normalized group, Qwen2.5-0.5B V4.10.1 reports the lowest **1.808500 NFC-text FineWiki BPB**, ahead of Qwen3 **1.824585** and MiniMax-M3 **1.841950**. Those three remain separate from the original-byte rows.

## Batches, timing and cost

| Tokenizer | Short / long batch | Training s | Initial compile s | Compile inside training s | Whole notebook s | Training CU | Total CU |
|---|---|---|---|---|---|---|---|
| Gemma 3 | 3×1,024 / 1×2,048 | 1,200.005 | 11.11 | 66.133 | 1,517.332 | 0.97334 | 1.23072 |
| Gemma 4 | 3×1,024 / 1×2,048 | 1,200.008 | 423.82 | 132.379 | 1,958.686 | 0.97334 | 1.58871 |
| o200k_base | 3×1,024 / 2×2,048 | 1,200.031 | 224.68 | 108.249 | 1,905.981 | 0.97336 | 1.54596 |
| BLOOM | 3×1,024 / 1×2,048 | 1,200.093 | 252.06 | 56.619 | 2,107.601 | 0.97341 | 1.70950 |
| Llama 3 | 3×1,024 / 2×2,048 | 1,200.017 | 86.21 | 117.877 | 1,830.649 | 0.97335 | 1.48486 |
| Qwen3 | 3×1,024 / 2×2,048 | 1,200.068 | 86.29 | 108.973 | 2,054.329 | 0.97339 | 1.66629 |
| DeepSeek-V3-Base | 3×1,024 / 2×2,048 | 1,200.003 | 87.35 | 117.148 | 1,971.013 | 0.97334 | 1.59871 |
| MiniMax-M3 | 3×1,024 / 2×2,048 | 1,200.035 | 85.68 | 108.724 | 2,171.884 | 0.97336 | 1.76164 |
| GLM-5.3 | 3×1,024 / 2×2,048 | 1,200.047 | 198.05 | 107.526 | 2,279.257 | 0.97337 | 1.84873 |
| Kimi-K3 | 3×1,024 / 2×2,048 | 1,200.031 | 192.14 | 109.654 | 2,242.826 | 0.97336 | 1.81918 |
| Qwen2.5-0.5B | 5×1,024 / 2×2,048 | 1,200.063 | 11.68 | 88.795 | 1,683.375 | 0.97338 | 1.36540 |

CU figures are estimates at the supplied **2.92 CU/hour**, not billing receipts or USD prices. Total CU covers the notebook through its report; connected runtime afterward adds cost.
Gemma 3 V4 and Gemma 4 V4.1.1 discover batches immediately; o200k V4.2.2 and later variants defer discovery until update 1,000. Earlier V4.2.1 is the fixed-batch o200k alternative; the supplied o200k result is from V4.2.2.
All keep the cumulative 3M short / 1M long schedule outside discovery. The timed window includes candidate compilation; initial compilation and evaluations are outside it. Whole-notebook timings also depend on cache reuse and data preparation.

## Training memory and hardware telemetry

Sampled active memory is **measured**, but synchronized samples can miss temporary peaks and runtime buffers. The compiler column is an **estimate**, not measured HBM usage. Device idle is from a post-save mixed diagnostic, not a whole-training MXU utilization measurement.

| Tokenizer | Capacity GiB | Sampled active GiB | Active % | Compiler + other resident estimate % | Diagnostic device idle % | EST. compute % peak | EST. HBM % peak |
|---|---|---|---|---|---|---|---|
| Gemma 3 | 15.748 | 6.024 | 38.250 | 81.988 | 0.800 | 32.51 | 56.77 |
| Gemma 4 | 15.748 | 6.296 | 39.978 | 81.995 | 0.800 | 32.21 | 56.24 |
| o200k_base | 15.748 | 5.641 | 35.821 | 77.011 | 1.100 | 51.48 | 60.15 |
| BLOOM | 15.748 | 5.543 | 35.201 | 79.134 | 0.900 | 32.71 | 56.60 |
| Llama 3 | 15.748 | 5.127 | 32.558 | 63.665 | 1.300 | 52.09 | 58.94 |
| Qwen3 | 15.748 | 5.381 | 34.167 | 68.863 | 1.500 | 51.67 | 59.17 |
| DeepSeek-V3-Base | 15.748 | 5.122 | 32.526 | 63.720 | 1.300 | 51.99 | 58.84 |
| MiniMax-M3 | 15.748 | 5.537 | 35.161 | 77.296 | 1.300 | 51.31 | 59.95 |
| GLM-5.3 | 15.748 | 5.476 | 34.773 | 69.188 | 1.100 | 51.88 | 59.49 |
| Kimi-K3 | 15.748 | 5.550 | 35.241 | 71.067 | 1.300 | 51.82 | 59.64 |
| Qwen2.5-0.5B | 15.748 | 5.695 | 36.166 | 74.092 | 0.900 | 54.40 | 59.02 |

**Measured matrix-unit utilization, measured memory-bandwidth utilization and host CPU idle are unavailable in all eleven supplied outputs.** The runtime did not export supported TPU utilization-counter messages. The two EST. columns use compiler FLOP/byte costs divided by observed diagnostic durations; they are not hardware-counter measurements.
Ten of the eleven runs report training/learning **PASS**, performance goal **FAIL**, profiling requirements **FAIL**, and telemetry **PARTIAL**. Qwen2.5-0.5B V4.10.1 reports performance **PASS**: it reached **1,683.375 s** whole-notebook time and **69,173.3 tokens/s** inside the 1,200-second window. Successful training still does not mean every requested hardware measurement was obtained.

## Operation timings

Milliseconds per optimizer update from the **post-save diagnostic**, using 16 short-context and 16 long-context updates at the final batches. Values sum HLO self-time, include forward/backward, exclude idle, and are not elapsed update wall time. The long batch is 1 for Gemma 3, Gemma 4 and BLOOM, and 2 for o200k, Llama 3, Qwen3, DeepSeek, MiniMax-M3, GLM-5.3, Kimi-K3 and Qwen2.5-0.5B. Operation timings are not comparisons at identical work per update.

| Tokenizer | Attention | Cross entropy | MLP | Optimizer | Other/fused | Vocabulary projection |
|---|---|---|---|---|---|---|
| Gemma 3 | 8.469 | 7.598 | 6.482 | 10.713 | 25.402 | 16.269 |
| Gemma 4 | 8.469 | 7.598 | 6.483 | 10.710 | 26.067 | 16.269 |
| o200k_base | 13.400 | 2.057 | 9.424 | 8.608 | 8.502 | 17.222 |
| BLOOM | 8.446 | 7.155 | 6.468 | 10.237 | 24.977 | 15.438 |
| Llama 3 | 13.429 | 1.273 | 9.423 | 6.122 | 7.775 | 11.083 |
| Qwen3 | 13.433 | 1.573 | 9.437 | 6.829 | 8.114 | 13.111 |
| DeepSeek-V3-Base | 13.429 | 1.373 | 9.422 | 6.139 | 7.784 | 11.124 |
| MiniMax-M3 | 13.401 | 1.956 | 9.424 | 8.674 | 8.507 | 17.363 |
| GLM-5.3 | 13.429 | 1.605 | 9.437 | 6.850 | 8.195 | 13.376 |
| Kimi-K3 | 13.438 | 1.611 | 9.331 | 7.208 | 8.279 | 14.165 |
| Qwen2.5-0.5B | 16.567 | 2.049 | 12.000 | 6.833 | 9.044 | 16.769 |

## Per-language final FineWiki BPB

Qwen3, Qwen2.5-0.5B and MiniMax-M3 columns use NFC text; the other columns use original text.

| Language | Gemma 3 | Gemma 4 | o200k_base | BLOOM | Llama 3 | Qwen3 (NFC) | DeepSeek-V3-Base | MiniMax-M3 (NFC) | GLM-5.3 | Kimi-K3 | Qwen2.5-0.5B (NFC) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arb_Arab | 1.598867 | 1.624386 | 1.546853 | 1.645917 | 1.450737 | 1.490803 | 1.459438 | 1.494030 | 1.502966 | 1.483904 | 1.466751 |
| cmn_Hani | 2.302597 | 2.309453 | 2.180197 | 2.417828 | 2.115211 | 2.155776 | 2.127665 | 2.266688 | 2.235220 | 2.228706 | 2.139456 |
| deu_Latn | 1.898481 | 1.986761 | 1.784658 | 2.013540 | 1.734710 | 1.910696 | 1.760218 | 1.897286 | 1.859746 | 1.755710 | 1.787779 |
| eng_Latn | 1.585709 | 1.589636 | 1.508901 | 1.611360 | 1.478534 | 1.501451 | 1.484132 | 1.507677 | 1.511974 | 1.519707 | 1.496905 |
| fra_Latn | 2.052126 | 2.058686 | 1.895834 | 2.041814 | 1.892778 | 1.877436 | 1.879039 | 1.919981 | 1.926191 | 1.911507 | 1.881764 |
| hin_Deva | 1.160201 | 1.149223 | 1.051578 | 1.106526 | 1.033069 | 1.054409 | 1.038038 | 1.048724 | 1.061695 | 1.042415 | 1.048562 |
| ibo_Latn | 2.378445 | 2.382442 | 2.214348 | 2.375571 | 2.185157 | 2.226825 | 2.199025 | 2.214610 | 2.230412 | 2.186012 | 2.214672 |
| jpn_Jpan | 1.742612 | 1.739637 | 1.609496 | 1.801762 | 1.542546 | 1.622719 | 1.555991 | 1.688672 | 1.605372 | 1.589959 | 1.607463 |
| por_Latn | 1.970525 | 1.956128 | 1.839927 | 1.935237 | 1.810502 | 1.845504 | 1.804885 | 1.830237 | 1.848501 | 1.862974 | 1.840282 |
| rus_Cyrl | 1.793660 | 1.821961 | 1.729455 | 1.797843 | 1.662710 | 1.671494 | 1.675160 | 1.685314 | 1.683996 | 1.735480 | 1.663059 |
| sot_Latn | 2.141096 | 2.192906 | 2.005366 | 2.154994 | 1.986588 | 2.024218 | 1.972348 | 2.026099 | 2.004102 | 2.037594 | 2.025179 |
| spa_Latn | 1.913336 | 1.893882 | 1.793359 | 1.880264 | 1.736058 | 1.768860 | 1.746945 | 1.760952 | 1.770045 | 1.786180 | 1.763132 |
| swh_Latn | 1.934032 | 1.953522 | 1.793087 | 1.879710 | 1.787653 | 1.811160 | 1.787957 | 1.828656 | 1.819725 | 1.823967 | 1.810528 |
| tsn_Latn | 2.006128 | 2.078069 | 1.871152 | 2.007315 | 1.862686 | 1.889637 | 1.849611 | 1.888881 | 1.912688 | 1.888707 | 1.893400 |
| xho_Latn | 2.410164 | 2.422625 | 2.271851 | 2.394424 | 2.193262 | 2.241187 | 2.199594 | 2.282027 | 2.230972 | 2.267467 | 2.232921 |
| zul_Latn | 2.222599 | 2.255053 | 2.115252 | 2.227699 | 2.048676 | 2.101187 | 2.037257 | 2.131367 | 2.105134 | 2.134764 | 2.064145 |

## Evidence and remaining files

- **All eleven tokenizer variants now have supplied completed results.** Kimi-K3 V4.9.1 adds 73,282,161 scored tokens, 61,066.9 tokens/s, and 1.828441 original-byte FineWiki BPB. Its BPB reduction is 3.683932, or 0.050271 BPB per million processed training tokens. Its final batches are 3×1,024 /2×2,048.
- Qwen2.5-0.5B V4.10.1 adds 83,012,293 scored tokens, 69,173.3 tokens/s and 1.808500 NFC-text FineWiki BPB. Its BPB reduction is 3.984979, or 0.048005 BPB per million processed training tokens, with final batches 5×1,024 /2×2,048. It is the first recorded run to report performance **PASS** and the first with 5×1,024 short batches.
- V4.10.1 has **two supplied cell outputs**: the tabulated 27 November 2026 run and the [earlier 30 October 2026 run](evidence/V4.10.1/cell-output-20261030.md), retained unchanged. In the earlier run, larger short-context candidates exceeded the memory estimate and were never executed, so discovery locked at 3×1,024 /2×2,048; it took 2,336.167 s and missed the notebook-time target. Only the later run is tabulated, and no rechecking after locking was performed in either run.
- V4.10.1 is delivered as a **54-notebook suite** covering the lab's registered tokenizers. The linked notebook is the Qwen 2.5 entry that produced the recorded run; the suite's other notebooks have no training result recorded here.
- GLM-5.3's pinned tokenizer.json SHA256 matches the existing GLM 4.7 /5.x lab profile. The training result retains its exact GLM-5.3 reference/revision; this establishes plain-text tokenizer identity, not equivalent upstream model quality or chat behavior.
- Full report ZIPs for **Gemma 3 V4, o200k V4.2.2, Llama 3 V4.4.1, Qwen3 V4.5.1, DeepSeek V4.6.1, MiniMax-M3 V4.7.1, GLM-5.3 V4.8.1, Kimi-K3 V4.9.1 and Qwen2.5-0.5B V4.10.1** would replace the cell-output evidence with exact machine-readable metrics, full logs and identities. The supplied cell outputs are enough to record the displayed results now.
- The [earlier incomplete Gemma 4 attempt](evidence/V4.1.1-incomplete/training.jsonl) ends at **48 successful updates / 81,918 scored tokens**. It has no final evaluation or completed result; the supplied files do not establish the termination cause. The completed Gemma 4 rerun is a separate attempt and is the table row above.
- [Evidence manifest](evidence-manifest.json) hashes every imported file. Original selected machine reports, training logs and pasted cell outputs are checked in unchanged. Weights, corpus text, tokenizer assets and raw profile archives are not included. No independent training replay was performed.
- [JSON](comparison.json) retains parsed values and evidence labels; [CSV](comparison.csv) provides flat training metrics. Rebuild using `python3 experiments/gemma-270m-colab/training-results/build_comparison.py` from the repository root. The builder validates evidence hashes and uses no accelerator libraries.
