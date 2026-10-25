# Gemma backbone — V4.9.1 / native Kimi K3 tokenizer

One **20-minute / 1,200-second** training run on **one TPU v5e-1**.
Keep the Gemma3_270M transformer and use the native text tokenizer from
[moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3), the latest
family listed in Moonshot's [official catalog](https://huggingface.co/moonshotai/models)
when checked **25 October 2026**. Run top to bottom.

| Item | V4.9.1 |
|---|---:|
| Mergeable byte-BPE tokens | **163,584** |
| Reserved/special ID range | **256** |
| Configured named entries within that range | **16** |
| Total native IDs | **163,840** |
| Additional packing PAD/BOS/EOS | **3** |
| Tied embedding/output table | **163,843 × 640** |
| Vocabulary parameters | **104,859,520** |
| Transformer/norm parameters | **100,326,016** |
| Total parameters | **205,185,536** |
| Initial batches | **3 × 1,024 / 1 × 2,048** |
| Discovery trigger | **1,000 successful updates**, earlier on recoverable memory failure |

Pin official revision `f831ab66814297da540d832a5235f8e904f29d06` and require
`tiktoken.model` SHA256
`b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103`.
Also pin and verify `tokenizer_config.json`, upstream `tokenization_kimi.py`
and `LICENSE`. The source file is saved for audit and **never imported**.
No model weights or remote Python execution. Existing **tiktoken 0.14.0**
executes the native byte ranks and the audited K3 regex.

Preserve the upstream **direct text encoder**: `allow_special_tokens=True`,
implemented by native `allowed_special="all"`. Build the complete 256-entry
reserved/special table from the 16 configured names and official fallback
spellings. Thus a literal `[BOS]` in source text maps to its native ID and
still contributes its literal **5 source bytes**. No native BOS/EOS is
automatically inserted. No chat template, multimodal processor or normalization.
This matches direct text encoding; full Transformers wrapper/chat parity is
outside this notebook's scope.

Retain the official **400,000-character slices** and **25,000-character
consecutive whitespace/non-whitespace limit**. Encode each frozen document
once; verify that native token bytes reconstruct every original UTF-8 byte.
This includes partial UTF-8 pieces and all native marker spellings.

Map native IDs 0..163839 to model IDs 1..163840. Packing PAD=0,
BOS=163841, EOS=163842. Native IDs, including native PAD if present as text,
remain separate from protocol padding. Keep the tied head, fresh random
weights, shared seed and non-embedding initialization fingerprint.
Only tokenizer and vocabulary dimensions change; the model remains Gemma.

Reuse the frozen **256 MiB** original corpus, holdouts and source caches.
**BPB and bytes/s use original bytes**, with no NFC view. Encode once, then
create 1,024 and 2,048 packings sequentially. Separate Kimi cache schemas and
a full-pipeline hash cover ranks, config, audited source, regex, special map,
text policy, chunking and native tiktoken version. Preserve previous caches.
Export native constructor settings, source files, ID mapping and identity
with the existing report bundle. HF_TOKEN remains for corpus sources.

Start at **3 × 1,024 / 1 × 2,048** for **1,000 successful updates**, then
discover both batches in at most **256 additional real updates**. Keep
**16-update windows**, **+1 sequence** candidates, **85% memory admission**,
**2% throughput improvement**, cap **32** and permanent locks. No candidate
compile starts with under **60 seconds** remaining. Discovery updates and
candidate compilation consume the same **1,200-second** wall-clock budget.

Keep the repeating **3M short / 1M long processed-token schedule** outside
discovery, independent context cursors and continuous model/Adam state.
Preserve existing memory recovery: an initial short-batch rejection can use
1 × 1,024 and trigger discovery early; execution recovery requires valid
surviving buffers/counters. Batch-one OOM, invalid donated state or a killed
runtime stops. No checkpoint restoration, model reset or silent restart.

Retain BF16 computation, FP32 master weights, native dense vocabulary loss,
AdamW **0.0003**, **5** warmup updates, clipping **1.0**, decay **0.01**,
seed **42**, initial/final held-out BPB, training memory accounting,
weights-only saving and the existing post-save hardware profile. Missing
actual counters remain unavailable and estimates stay separately labelled.
Package pins are unchanged. **Static and CPU checks only during authoring;
no accelerator initialization, device tests or training.**
