# V4.10.1: 54 separate Tokenizer Lab notebooks

Upload one notebook to Colab, select TPU v5e-1 and run top to bottom. Every notebook embeds its exact tokenizer assets; only that notebook is needed.

**Each run:**1200 seconds; initial3 ×1024 /1 ×2048; discovery after1000 successful updates (earlier on recoverable memory failure);3M/1M context cycle; same Gemma backbone/optimizer/measurements. No checkpoint restoration.

**Metrics:** original-byte scoring, or declared NFC-normalized input. If native unknowns or lossy text occur, train natively and mark BPB unavailable; use held-out native token loss and coverage. Token losses/token rates use different units across tokenizers.

**Snapshot scope:** one notebook per registry ID, including controls and legacy adapters. Model aliases listed under one entry are not duplicate tokenizers. Exact assets/native adapter settings are embedded. Legacy ports retain their declared wrapper-parity limits; the reconstructed Gemma parent control retains its recorded provenance.

| Registry ID / notebook | Tokenizer | Defined IDs | Model parameters | Input normalization |
|---|---|---:|---:|---|
| [gemma4](notebooks/gemma_270m_colab_v5e1_V4_10_1__gemma4.ipynb) | Gemma4 | 262,144 | 268,100,096 | original source |
| [bloom](notebooks/gemma_270m_colab_v5e1_V4_10_1__bloom.ipynb) | BLOOM | 250,680 | 260,763,136 | original source |
| [jais](notebooks/gemma_270m_colab_v5e1_V4_10_1__jais.ipynb) | JAIS Family 256M | 84,992 | 154,722,816 | original source |
| [o200k](notebooks/gemma_270m_colab_v5e1_V4_10_1__o200k.ipynb) | Native o200k | 200,000 | 228,327,936 | original source |
| [gemma_v31](notebooks/gemma_270m_colab_v5e1_V4_10_1__gemma_v31.ipynb) | Gemma V3.1 | 264,145 | 269,380,736 | original source |
| [gemma3_parent](notebooks/gemma_270m_colab_v5e1_V4_10_1__gemma3_parent.ipynb) | Gemma 3 parent control | 262,145 | 268,100,736 | original source |
| [glm_original_en](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm_original_en.ipynb) | glm-10b tokenizer | 50,265 | 132,497,536 | original source |
| [glm_original_zh](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm_original_zh.ipynb) | glm-10b-chinese tokenizer | 50,010 | 132,334,336 | original source |
| [chatglm1](notebooks/gemma_270m_colab_v5e1_V4_10_1__chatglm1.ipynb) | chatglm-6b tokenizer | 130,344 | 183,748,096 | original source |
| [chatglm2](notebooks/gemma_270m_colab_v5e1_V4_10_1__chatglm2.ipynb) | chatglm2-6b tokenizer | 64,794 | 141,796,096 | original source |
| [chatglm3_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__chatglm3_base.ipynb) | chatglm3-6b-base tokenizer | 64,798 | 141,798,656 | original source |
| [chatglm3](notebooks/gemma_270m_colab_v5e1_V4_10_1__chatglm3.ipynb) | chatglm3-6b tokenizer | 64,798 | 141,798,656 | original source |
| [glm4_native](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm4_native.ipynb) | glm-4-9b tokenizer | 151,343 | 197,187,456 | original source |
| [glm4](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm4.ipynb) | glm-4-9b-chat-hf tokenizer | 151,343 | 197,187,456 | original source |
| [glm_edge](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm_edge.ipynb) | glm-edge-1.5b-chat tokenizer | 59,260 | 138,254,336 | original source |
| [glm4_0414](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm4_0414.ipynb) | GLM-4-9B-0414 tokenizer | 151,343 | 197,187,456 | original source |
| [glm45](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm45.ipynb) | GLM-4.5 tokenizer | 151,365 | 197,201,536 | original source |
| [glm47_flash](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm47_flash.ipynb) | GLM 4.7 Flash / GLM 5.x | 154,856 | 199,435,776 | original source |
| [glm_roberta_large](notebooks/gemma_270m_colab_v5e1_V4_10_1__glm_roberta_large.ipynb) | glm-roberta-large tokenizer | 50,268 | 132,499,456 | original source |
| [qwen1_native](notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen1_native.ipynb) | Qwen-1_8B tokenizer | 151,851 | 197,512,576 | NFC copy |
| [qwen1_hf](notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen1_hf.ipynb) | Qwen 1 HF / Qwen 1.5 / Qwen 2 | 151,646 | 197,381,376 | NFC copy |
| [codeqwen15](notebooks/gemma_270m_colab_v5e1_V4_10_1__codeqwen15.ipynb) | CodeQwen1.5-7B tokenizer | 92,302 | 159,401,216 | NFC copy |
| [qwen25](notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen25.ipynb) | Qwen 2.5 / Qwen 3 base / MiMo 1 / Kimi Dev | 151,665 | 197,393,536 | NFC copy |
| [qwen3](notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen3.ipynb) | Qwen 3 / QwQ / MiMo V2 Flash | 151,669 | 197,396,096 | NFC copy |
| [qwen35](notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen35.ipynb) | Qwen3.5-0.8B tokenizer | 248,070 | 259,092,736 | NFC copy |
| [qwen35_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen35_base.ipynb) | Qwen3.5-0.8B-Base tokenizer | 248,066 | 259,090,176 | NFC copy |
| [qwen38](notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen38.ipynb) | Qwen3.8-27B tokenizer | 248,077 | 259,097,216 | NFC copy |
| [deepseek_coder1](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_coder1.ipynb) | deepseek-coder-1.3b-base tokenizer | 32,022 | 120,822,016 | original source |
| [deepseek_coder15](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_coder15.ipynb) | deepseek-coder-7b-base-v1.5 tokenizer | 100,016 | 164,338,176 | original source |
| [deepseek_llm](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_llm.ipynb) | deepseek-llm-7b-base tokenizer | 100,015 | 164,337,536 | original source |
| [deepseek_math_7b_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_math_7b_base.ipynb) | DeepSeek Math / V2 | 100,002 | 164,329,216 | original source |
| [deepseek_coder_v2](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_coder_v2.ipynb) | DeepSeek Coder V2 / V2.5 | 100,018 | 164,339,456 | original source |
| [deepseek_v3_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_v3_base.ipynb) | DeepSeek-V3-Base tokenizer | 128,815 | 182,769,536 | original source |
| [deepseek_r1](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_r1.ipynb) | DeepSeek-R1 tokenizer | 128,815 | 182,769,536 | original source |
| [deepseek_v31_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_v31_base.ipynb) | DeepSeek-V3.1-Base tokenizer | 128,815 | 182,769,536 | original source |
| [deepseek_v32](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_v32.ipynb) | DeepSeek-V3.2 tokenizer | 128,815 | 182,769,536 | original source |
| [deepseek_v4_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_v4_base.ipynb) | DeepSeek-V4-Flash-Base tokenizer | 129,280 | 183,067,136 | original source |
| [deepseek_v41](notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_v41.ipynb) | DeepSeek-V4.1-Flash tokenizer | 129,280 | 183,067,136 | original source |
| [mimo_v25_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__mimo_v25_base.ipynb) | MiMo-V2.5-Base tokenizer | 151,675 | 197,399,936 | NFC copy |
| [mimo_v26_distill_qwen](notebooks/gemma_270m_colab_v5e1_V4_10_1__mimo_v26_distill_qwen.ipynb) | MiMo-V2.6-Distill-Qwen-9B tokenizer | 248,077 | 259,097,216 | NFC copy |
| [minimax_text01](notebooks/gemma_270m_colab_v5e1_V4_10_1__minimax_text01.ipynb) | MiniMax-Text-01 tokenizer | 200,026 | 228,344,576 | NFC copy |
| [minimax_m1](notebooks/gemma_270m_colab_v5e1_V4_10_1__minimax_m1.ipynb) | MiniMax-M1-40k tokenizer | 200,036 | 228,350,976 | NFC copy |
| [minimax_m2](notebooks/gemma_270m_colab_v5e1_V4_10_1__minimax_m2.ipynb) | MiniMax-M2 tokenizer | 200,054 | 228,362,496 | NFC copy |
| [minimax_m3](notebooks/gemma_270m_colab_v5e1_V4_10_1__minimax_m3.ipynb) | MiniMax-M3 tokenizer | 200,061 | 228,366,976 | NFC copy |
| [gpt2](notebooks/gemma_270m_colab_v5e1_V4_10_1__gpt2.ipynb) | GPT-2 (native) | 50,257 | 132,492,416 | original source |
| [llama3](notebooks/gemma_270m_colab_v5e1_V4_10_1__llama3.ipynb) | Llama 3 (native) | 128,256 | 182,411,776 | original source |
| [moonlight](notebooks/gemma_270m_colab_v5e1_V4_10_1__moonlight.ipynb) | Moonlight 16B-A3B / Instruct | 163,842 | 205,186,816 | original source |
| [kimi_vl](notebooks/gemma_270m_colab_v5e1_V4_10_1__kimi_vl.ipynb) | Kimi VL / VL Thinking | 163,842 | 205,186,816 | original source |
| [kimi_k2_base](notebooks/gemma_270m_colab_v5e1_V4_10_1__kimi_k2_base.ipynb) | Kimi K2 Base | 163,842 | 205,186,816 | original source |
| [kimi_k2](notebooks/gemma_270m_colab_v5e1_V4_10_1__kimi_k2.ipynb) | Kimi K2 Instruct / 0905 | 163,840 | 205,185,536 | original source |
| [kimi_k2_thinking](notebooks/gemma_270m_colab_v5e1_V4_10_1__kimi_k2_thinking.ipynb) | Kimi K2 Thinking | 163,840 | 205,185,536 | original source |
| [kimi_linear](notebooks/gemma_270m_colab_v5e1_V4_10_1__kimi_linear.ipynb) | Kimi Linear Base / Instruct | 163,842 | 205,186,816 | original source |
| [kimi_k25](notebooks/gemma_270m_colab_v5e1_V4_10_1__kimi_k25.ipynb) | Kimi K2.5 / K2.6 / K2.7 Code | 163,840 | 205,185,536 | original source |
| [kimi_k3](notebooks/gemma_270m_colab_v5e1_V4_10_1__kimi_k3.ipynb) | Kimi K3 | 163,840 | 205,185,536 | original source |

**Hardware reports retained:** training memory/capacity, matrix-unit utilization, HBM bandwidth, host/device idle time and operation timings. Missing actual counters stay unavailable; estimates are separate.

Authoring checks are static and CPU-only. No training or accelerator initialization. See verification_report.json for measured validation results.
