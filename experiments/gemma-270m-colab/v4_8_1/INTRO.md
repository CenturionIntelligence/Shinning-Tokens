# Gemma backbone — V4.8.1 / official GLM-5.3 tokenizer

One **20-minute / 1,200-second** training run on **one TPU v5e-1**.
Use the same Gemma3_270M transformer with the official
[zai-org/GLM-5.3 tokenizer](https://huggingface.co/zai-org/GLM-5.3).
GLM-5.3 is the latest GLM release family listed in the official
[model catalog](https://huggingface.co/zai-org/models), checked **25 October 2026**.
Only tokenization and vocabulary dimensions change. Run top to bottom.

| Item | V4.8.1 |
|---|---:|
| Base vocabulary entries | **154,820** |
| Added IDs, including 18 marked special | **36** |
| Total defined native IDs | **154,856** |
| Additional packing PAD/BOS/EOS | **3** |
| Tied embedding/output table | **154,859 × 640** |
| Vocabulary parameters | **99,109,760** |
| Transformer/norm parameters | **100,326,016** |
| Total parameters | **199,435,776** |
| Initial batches | **3 × 1,024 / 1 × 2,048** |
| Discovery trigger | **1,000 completed updates**, earlier on recoverable memory failure |

Download official `tokenizer.json` at pinned revision
`ba32f8c19c8738e2c57c71798c601d477a7bf844`; require SHA256
`19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`.
The project registry records byte-identical tokenizer files in GLM-5,
GLM-5.1, GLM-5.2, GLM-5.3 and GLM-5.3-Flash. This notebook downloads
from **GLM-5.3**, freezes that exact identity and never follows a moving `main`.

Execute its official BPE, regex and added-token matching with the already
pinned **tokenizers 0.23.3**. It has **no normalizer**: decomposed `e` plus
U+0301 remains **3 UTF-8 bytes**, with no NFC conversion. Keep
`add_special_tokens=False`, no automatic native prefix/suffix or chat template.
Literal GLM marker spellings retain the official added-token matching.
No model weights, remote Python or GLM model architecture are loaded.

Map native IDs 0..154855 to model IDs 1..154856. Protocol PAD=0,
BOS=154857 and EOS=154858. Native ID 0 is a real token and maps to 1,
so it cannot be confused with padding. Keep the tied vocabulary table,
fresh random initialization, seed and shared backbone fingerprint.

Reuse the frozen **256 MiB** original source corpus, holdouts and source
caches. Encode each document once, reconstruct every original UTF-8 byte,
assign exact token-byte lengths, then pack 1,024 and 2,048 sequentially.
Handle added-token spellings as literal UTF-8 and ordinary pieces as bytes,
including fragments of multibyte characters. Reject any byte mismatch.
Separate GLM encoding/packing identities preserve previous tokenizer caches.

**BPB and bytes/s use original source bytes.** This version does not build
the NFC scoring copy used by the Qwen3 and MiniMax-M3 notebooks. Their NFC
metrics use a different text basis; keep that distinction when comparing.
HF_TOKEN remains for corpus sources, including Stack-smol.

Start at **3 × 1,024 / 1 × 2,048** for **1,000 successful updates**.
Then discover both batches in at most **256 additional real updates**,
using **16-update windows**, **+1 sequence** candidates, **85% memory
admission**, **2% throughput improvement** and cap **32**. Lock once;
no later rechecks. No candidate compile starts with under **60 seconds**
left. Discovery updates and candidate compilation consume the same
**1,200-second** wall-clock budget. Model/Adam state continues without resets.

Keep the repeating **3M short / 1M long processed-token schedule** outside
discovery. Discovery temporarily measures both contexts, then returns to
the cumulative schedule. Preserve independent context cursors and existing
memory recovery. Initial short-batch rejection may fall back to 1 × 1,024
and trigger discovery early; execution recovery requires valid surviving
buffers and counters. Batch-one OOM, invalid donated state or a killed
runtime stops the run. No checkpoint restoration or silent restart.

Retain BF16 computation, FP32 master weights, native dense vocabulary loss,
AdamW **0.0003**, **5** warmup updates, clipping **1.0**, decay **0.01**,
seed **42**, initial/final held-out BPB, memory reporting, weights-only
saving and the existing post-save hardware profile. Missing actual counters
remain unavailable and estimates are separately labelled. Package pins stay
unchanged. Static and CPU tokenizer/data checks only during authoring;
**no accelerator initialization, device tests or training**.
