# V4.8.1

Upload `../gemma_270m_colab_v5e1_V4_8_1.ipynb` to Colab, select TPU v5e-1
and run top to bottom. Only the notebook is required.

Official **GLM-5.3 tokenizer**, the latest family checked on 25 October 2026.
154856 native IDs, tied table 154859 ×640, **199435776 parameters** with
the same Gemma3_270M transformer. Pin the official repo, revision and SHA256.
The registry independently records this tokenizer identity across GLM-5.x
and GLM-5.3-Flash. No model weights or remote Python are loaded.

No normalization; original-byte scoring. Preserve added-token matching,
disable automatic native special-token insertion and avoid chat formatting.
Reuse frozen raw data; encode once and pack both contexts. Verify exact byte
reconstruction, including added-token spellings and partial UTF-8 pieces.
GLM cache identities are separate from previous versions.

Keep **1200 seconds**, initial **3 ×1024 /1 ×2048**, discovery after
**1000 successful updates** (earlier on recoverable memory failure), and
the **3M/1M** cycle outside discovery. Model/controller/optimizer/memory
recovery/profile code and package pins remain unchanged.

`glm_tokenizer.py` supplies embedded tokenizer code. `build_notebook.py`
exclusively creates the notebook, runner and hash provenance from the
original-byte V4.6.1 baseline; this avoids inheriting MiniMax's NFC scoring
copy while preserving the established operating policy and measurements.

Authoring checks are static and CPU tokenizer/byte/packing/scoring only.
No TPU/device tests, accelerator initialization or model training.
