# V4.9.1 engineering contract

- Native Kimi K3 text tokenizer at official revision
  f831ab66814297da540d832a5235f8e904f29d06. Rank SHA256
  b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103.
  Pin ranks, config, audited source and license independently.
- Use native tiktoken 0.14.0 with the audited official K3 regex, all 163584
  mergeable ranks and the complete 256-ID reserved/special table. Match the
  direct upstream encoder with allowed_special=all and 400000/25000-character
  reference chunking. No automatic native BOS/EOS, normalization or chat format.
- Never import downloaded Python. Save source only as checksum-verified audit
  data. No model weights or chat/multimodal processor.
- Map 163840 native IDs to 1..163840; packing PAD=0, BOS=163841, EOS=163842.
  Tied table 163843 ×640, exactly 205185536 parameters.
- Preserve Gemma backbone, initialization check, optimizer, loss, package pins,
  frozen corpus, holdouts, memory recovery, measurements and timing policy.
- Original-byte BPB. Encode once, verify every original byte, pack both contexts.
  Separate Kimi cache schemas with full-pipeline hash, not just rank-file hash.
- Initial 3 ×1024 /1 ×2048, discovery after1000 successful updates (earlier on
  recoverable memory failure). At most256 discovery updates, 16-update windows,
  85% admission, +2% throughput acceptance, cap32; lock once.
- Retain1200 training seconds, cumulative3M/1M schedule outside discovery and
  continuous model/Adam state. No restoration, reset or hidden restart.
- Exclusively create a new notebook. CPU tokenizer/reference/byte/packing and
  static checks only; no device tests, accelerator initialization or training.
