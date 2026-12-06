# V4.10.1 — all Tokenizer Lab notebooks

[Open the 54-notebook index](INDEX.md). Each file in `notebooks/` is independent:
upload that notebook to Colab, select TPU v5e-1 and run top to bottom. Its exact
pinned tokenizer assets and native adapter snapshot are embedded. No supporting
files, local Tokenizer Lab installation or tokenizer downloads are required.
HF_TOKEN remains necessary for the unchanged corpus sources.

Each notebook preserves 1200 training seconds, initial 3 ×1024 /1 ×2048,
discovery after1000 successful updates (earlier on recoverable memory failure),
the3M/1M cycle, Gemma backbone, optimizer, package pins, memory recovery and all
existing hardware measurements. No checkpoint restoration or silent retry.

There is one notebook per registry ID, including controls and legacy ports.
Aliases sharing an entry are not duplicate tokenizer files. Defined native IDs
are densely mapped away from protocol PAD=0; holes are omitted. Text-only
legacy ports retain their documented wrapper-parity limits. In particular,
ChatGLM1's Lab adapter exposes130344 text IDs; its registry model declaration
is150344. These are not silently treated as the same count. The reconstructed
Gemma parent control and local V3.1 tokenizer retain their snapshot provenance.

Declared NFC remains enabled on a separate unchanged-provenance scoring copy.
Other native encodings use frozen original input. Every document is encoded
once before both context packings. Native offsets assign each input UTF-8 byte
once; repeated offsets cannot duplicate bytes. Zero-token documents retain
protocol EOS. The source corpus is never silently altered or substituted.

As explicitly requested, native unknowns remain real training targets. Any
unknown or non-reconstructible scoring input disables text BPB for that run.
The notebook still trains and reports held-out text-token loss, unknown rates,
zero-token document counts and reconstruction coverage. No pseudo-BPB is
reported. Actual BPB availability is determined on the prepared run corpus;
synthetic fixture guard triggers are validation cases, not real training results.

The suite manifest records exact assets, source and notebook hashes, native ID
counts, model dimensions and normalization policies. The generated notebook
archive contains only the54 ready-to-upload notebooks, index, README, manifest
and verification report. Source helpers and per-tokenizer runners remain here
for review; the notebooks do not depend on them.

Validation passed for all54 entries:648 native ID-parity samples,216 packed
context/split checks, full preparation and cache reuse, unchanged source data,
original/NFC byte counts, unknown-mode BPB gating, dependency/model/controller
invariants, notebook schemas, embedded asset extraction and unavailable-value
display. No JAX import, accelerator initialization, device tests or training.
See `verification_report.json` for the per-entry results.

`build_suite.py` uses the frozen registry/adapter/inventory snapshots plus the
existing pinned local assets to create new artifacts exclusively. It refuses
to replace an existing generated suite; use a new revision for later changes.
`verify_suite.py` performs CPU preparation/native parity checks.
`validate_notebooks.py` checks generated files and executes only their CPU
asset/config cells. It never runs a training phase.
