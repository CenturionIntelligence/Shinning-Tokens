# V4.8.1 engineering contract

- Use official zai-org/GLM-5.3 tokenizer.json pinned to revision
  ba32f8c19c8738e2c57c71798c601d477a7bf844, SHA256
  19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d.
- Preserve official BPE, regex, all 36 added IDs and absence of normalization.
  Plain text with add_special_tokens=False; no chat template, automatic native
  prefix/suffix, remote Python or pretrained weights.
- Require 154856 contiguous native IDs. Map to 1..154856; packing PAD=0,
  BOS=154857, EOS=154858. Tied table 154859 ×640; 199435776 parameters.
- Keep the Gemma transformer, backbone initialization fingerprint, loss,
  optimizer, dependency pins, original frozen corpus and holdouts unchanged.
- Original-byte BPB and byte throughput. Encode once, verify exact bytes for
  every document, pack both contexts sequentially. Separate GLM cache schemas.
- Initial 3 ×1024 /1 ×2048. Discovery after 1000 successful updates, earlier
  on recoverable memory failure. At most 256 discovery updates, 16-update
  windows, 85% memory admission, +2% acceptance, cap32, then permanent locks.
- Retain 1200 training seconds, cumulative 3M/1M schedule outside discovery,
  continuous model/Adam state, existing memory/profile reports and saving.
  No checkpoint restoration, reset or hidden restart.
- Exclusively create a new notebook and preserve previously delivered files.
  Static and CPU tokenizer/data checks only; no device tests or training.
