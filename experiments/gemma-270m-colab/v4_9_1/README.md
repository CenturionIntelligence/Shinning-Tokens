# V4.9.1

Upload `../gemma_270m_colab_v5e1_V4_9_1.ipynb` to Colab, select TPU v5e-1
and run top to bottom. Only the notebook is required.

Native **Kimi K3 tokenizer** with the same Gemma transformer. **163840 IDs**,
tied table **163843 ×640**, **205185536 parameters**. Pinned official ranks,
config, audited Python source and license; downloaded Python is never imported.
The existing tiktoken0.14.0 package performs encoding.

Match upstream direct text encoding with all native specials allowed and
400000/25000-character reference chunking. No automatic BOS/EOS, normalization,
chat template or multimodal processing. Full Transformers wrapper parity is
not claimed. Original-byte scoring, exact reconstruction, encode once and both
context packings. Cache identity includes the complete tokenizer pipeline.

Keep **1200 seconds**, initial **3 ×1024 /1 ×2048**, discovery after
**1000 successful updates** (earlier after recoverable memory failure),
**3M/1M** cycle, existing model/Adam state, measurements and memory recovery.

`kimi_tokenizer.py` supplies native tokenizer helpers; `build_notebook.py`
exclusively creates the self-contained notebook, runner and hash provenance
from preserved V4.8.1. Report bundle includes the native constructor settings,
all source assets, ID mapping and tokenizer identity.

Authoring checks are static and CPU tokenizer/reference/byte/packing/scoring.
No TPU/device tests, accelerator initialization or training.
