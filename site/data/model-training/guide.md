# Model training in Tokenizer Lab

Open **Model training** in the sidebar, or open the training section when
comparing tokenizers or inspecting a vocabulary. Nine completed 20-minute
TPU v5e-1 runs are available. Other tokenizers show “No training result supplied”.
Reading these saved results starts no training and requires no tokenizer assets.

Filter by tokenizer and scoring text. Original-byte results and the official
NFC-normalized Qwen3/MiniMax-M3 results appear in separate tables. Lower FineWiki macro BPB is
better. Each score averages 16 languages at 1,024-token evaluation context.
Compare processed training tokens, tokens/s, scoring bytes/s, model parameters,
sampled active device memory, selected short/long batches, timing and estimated CU.
Expand a run for per-language BPB, operation timings, memory estimates and sources.

The interactive **BPB reduction vs. training tokens** chart shows all nine
recorded runs. Dots use distinct colors and small tokenizer labels. Click a dot
or its legend name to inspect **(initial BPB − final BPB) per million processed
training tokens**, total tokens and total BPB reduction. Keyboard users can select
the legend buttons; Escape clears selection. The green area is above the straight
least-squares line fitted to the seven original-byte runs. Qwen3 and MiniMax-M3 stay
visible but are excluded from the fit because their scoring text is NFC-normalized.
The fit has **R² ≈ 0.145** and is descriptive; it is not a training trajectory or
a causal estimate of learning from more tokens. Starting BPB and token units
differ. The chart shows the complete study; table filters below it affect only
the result tables. The chart and its interactions work offline with no chart CDN.

All runs keep the Gemma3_270M transformer with **100,326,016 backbone
parameters** and width **640**. Tokenizer vocabularies resize the tied input/output
table, changing total parameters. These results describe this training setup;
they are not scores for pretrained Llama, Qwen, DeepSeek or other upstream models.
There is one completed run per tokenizer, with no independent replay. Discovery
timing, long batches, compilation and cache reuse differ. Small BPB differences
do not establish a repeatable winner.

Processed tokens and bytes include repeated corpus exposure. Tokenizers have
different token units. NFC-normalized BPB/bytes/s cannot be directly
ranked against original-byte measurements without a common-text rescore.
The Gemma 3 result used the official 270M tokenizer; the lab's existing parent
profile is reconstructed from a different reference artifact. The UI marks this
as a **related run, parity unverified**. Unrelated family profiles do not inherit results.
GLM-5.3 maps to the existing GLM 4.7 /5.x profile only after verifying its
recorded revision and tokenizer.json hash against the registry alias. Its exact
GLM-5.3 reference/revision remain recorded; this does not equate model quality
or chat wrappers.

Sampled active memory is measured at synchronized boundaries and may miss
temporary peaks or runtime buffers. Compiler memory and compute/HBM utilization
percentages are **estimates**. Actual matrix-unit utilization, memory-bandwidth
utilization and host CPU idle are **unavailable** in the supplied reports.
Device idle and operation timings come from a post-save mixed diagnostic, not
the whole training window. Diagnostic batch shapes differ between runs.

CU figures use the supplied **2.92 CU/hour** and are estimates, not invoices.
The 1,200-second training window includes candidate compilation. Initial
compilation, evaluation, saving and profiling add time outside that window.
No checkpoint restoration checks were performed, as requested.

## Evidence and rebuilding

Two runs have machine-readable reports; seven use original supplied cell outputs
and retain displayed precision. The source reports, parser, hashes, incomplete
Gemma 4 attempt and full comparison are in the
[training evidence directory](https://github.com/godkdf/Shinning-Tokens/tree/main/experiments/gemma-270m-colab/training-results).
Source evidence links need internet access. The app's JSON, CSV and this guide
are included in new source and portable bundles for offline viewing; existing
downloaded bundles need rebuilding or replacing to receive the update.

From the source checkout, run `uv run --frozen tokenizer-lab build-site`.
The training exporter verifies original evidence hashes, regenerates the
comparison in memory and rejects stale or edited aggregates. It maps only the
recorded tokenizer entries and checks their notebook references/revisions.
It never initializes an accelerator, downloads weights or starts training.
The frozen intrinsic benchmark hubs and their observation counts stay unchanged.
