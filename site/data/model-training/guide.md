# Model training in Tokenizer Lab

Open **Model training** in the sidebar, or open the training section when
comparing tokenizers or inspecting a vocabulary. Ten completed 20-minute
TPU v5e-1 runs are available. Other tokenizers show “No training result supplied”.
Reading these saved results starts no training and requires no tokenizer assets.

Filter by tokenizer and scoring text. Original-byte results and the official
NFC-normalized Qwen3/MiniMax-M3 results appear in separate tables. Lower FineWiki macro BPB is
better. Each score averages 16 languages at 1,024-token evaluation context.
Compare processed training tokens, tokens/s, scoring bytes/s, model parameters,
sampled active device memory, selected short/long batches, timing and estimated CU.
Expand a run for per-language BPB, operation timings, memory estimates and sources.

## Human and code learning scores

The training view, tokenizer comparison cards and CSV/JSON downloads include
`learning_score_human`, `learning_score_code` and `learning_score_avg`.
Each is higher-is-better. Sort by any of them within the existing scoring-text
groups, or select a tokenizer to inspect its compression and variance inputs.

```text
L = (initial FineWiki macro BPB - final FineWiki macro BPB) / initial FineWiki macro BPB
learning_score_human = L * tokens/s * human bytes/token / (native_ids * (1 + human CV^2))
learning_score_code  = L * tokens/s * code bytes/token  / (native_ids * (1 + code CV^2))
learning_score_avg   = (learning_score_human + learning_score_code) / 2
```

Human compression uses all 24 languages in `fineweb-mixture-v0.1` (5,941
documents, 23,437,127 original UTF-8 bytes). Code compression uses all 32
programming languages in the `code-realistic-v0.1` **evaluation** split
(25,600 files, 349,950,255 original UTF-8 bytes), excluding training and derived
code views. Each domain's bytes/token is total original bytes divided by total
tokens, rather than an average of language-level ratios.

For each language, normalize compression by the best exact-roundtrip bytes/token
in the fixed ten-profile training panel. CV is the **population** standard
deviation divided by the mean of those relative compression ratios. Languages
have equal weight within each domain's variance term. A CV of zero applies no
penalty; CV 0.5 multiplies the domain score by 0.8. The panel remains fixed when
filters change or future training runs are added; changing the panel requires an
explicit scoring-protocol revision.

Both domains use the same **FineWiki** learning improvement and mixed-corpus
training throughput. The code score does **not** measure code-only learning.
The scores estimate text flow using separate compression corpora and explicitly
penalize vocabulary size beyond its effect on throughput. They are descriptive
heuristics, not validated predictors of model capability or 10B training cost.
The 50/50 average weights the human and code domains equally; it does not imply
that the actual training mixture was 50% code.

Candidate compression includes all original source documents, even those with
nonexact round trips. Per-domain nonexact-document counts remain visible in run
details and JSON; scores add no separate fidelity penalty. Gemma 3 retains its
related-profile warning. The JSON records corpus hashes, the frozen reference
panel, per-language references, input counts, CVs and unrounded scores. The CSV
preserves the original comparison columns and appends the three derived scores;
the evidence comparison itself is unchanged.

The interactive **BPB reduction vs. training tokens** chart shows all eleven
recorded runs. Dots use distinct colors and small tokenizer labels. Click a dot
or its legend name to inspect **(initial BPB − final BPB) per million processed
training tokens**, total tokens and total BPB reduction. Keyboard users can select
the legend buttons; Escape clears selection. The green area is above the straight
least-squares line fitted to the eight original-byte runs. Qwen3 and MiniMax-M3 stay
visible but are excluded from the fit because their scoring text is NFC-normalized.
The fit has **R² ≈ 0.190** and is descriptive; it is not a training trajectory or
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

Two runs have machine-readable reports; eight use original supplied cell outputs
and retain displayed precision. The source reports, parser, hashes, incomplete
Gemma 4 attempt and full comparison are in the
[training evidence directory](https://github.com/CenturionIntelligence/Shinning-Tokens/tree/main/experiments/gemma-270m-colab/training-results).
Source evidence links need internet access. The app's JSON, CSV and this guide
are included in new source and portable bundles for offline viewing; existing
downloaded bundles need rebuilding or replacing to receive the update.

From the source checkout, run `uv run --frozen tokenizer-lab build-site`.
The training exporter verifies original evidence hashes, regenerates the
comparison in memory and rejects stale or edited aggregates. It maps only the
recorded tokenizer entries and checks their notebook references/revisions.
It never initializes an accelerator, downloads weights or starts training.
The frozen intrinsic benchmark hubs and their observation counts stay unchanged.
