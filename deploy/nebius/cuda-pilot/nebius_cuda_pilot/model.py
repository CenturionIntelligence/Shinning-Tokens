"""PyTorch port of the Gemma3_270M backbone used by the V4.10.1 pilot.

Architecture copied from google-deepmind/gemma `gm.nn.Gemma3_270M`:
  * embed_dim 640, hidden_dim 2048, 18 layers, 4 query heads, 1 KV head,
    head_dim 256, tied input/output embedding table, no biases;
  * 4 norms per layer (pre/post attention, pre/post feed-forward) + final norm,
    all zero-scale RMSNorm (weight = 1 + scale) with epsilon 1e-6;
  * 5 local sliding-window layers (window 512, RoPE base 10,000) then 1 global
    layer (RoPE base 1,000,000), repeated 3 times;
  * QK RMSNorm over head_dim, query pre-attention scalar 1/sqrt(head_dim),
    GELU (tanh approximation) gated MLP, no logit softcapping;
  * input embedding scaled by sqrt(embed_dim), tied output projection;
  * BF16 compute with FP32 master weights (parameters stay FP32 in the module,
    each forward casts weights to the compute dtype).

Parameter count: 100,326,016 backbone + 129,283 x 640 tied table = 183,067,136.
Random initialisation (normal std 0.01, norms 1.0), seed 42; no pretrained
weights. The Flax parameter tree digest cannot be reproduced bit-exactly by
PyTorch's RNG; the CUDA result records its own `initial_backbone_sha256`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EXPECTED_BACKBONE_PARAMETERS, EXPECTED_MODEL_ROWS, EXPECTED_TOTAL_PARAMETERS, HIDDEN_SIZE


@dataclasses.dataclass(frozen=True)
class Gemma3Config:
    vocab_size: int = EXPECTED_MODEL_ROWS
    embed_dim: int = HIDDEN_SIZE
    hidden_dim: int = 2048
    num_heads: int = 4
    head_dim: int = 256
    num_kv_heads: int = 1
    num_layers: int = 18
    sliding_window: int = 512
    local_base_frequency: float = 10_000.0
    global_base_frequency: float = 1_000_000.0
    rms_eps: float = 1e-6
    attention_pattern: tuple[str, ...] = (
        "local", "local", "local", "local", "local", "global",
    )

    def layer_attention_types(self) -> tuple[str, ...]:
        pattern = self.attention_pattern
        repeated = pattern * (self.num_layers // len(pattern)) + pattern[: self.num_layers % len(pattern)]
        return repeated[: self.num_layers]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normed = x * torch.rsqrt(variance + self.eps).to(dtype)
        return normed * self.weight.to(dtype)


def apply_rope(inputs: torch.Tensor, positions: torch.Tensor, base_frequency: float) -> torch.Tensor:
    """Gemma RoPE: rotate the two halves of head_dim, positions per token."""
    head_dim = inputs.shape[-1]
    dtype = inputs.dtype
    exponents = (2.0 / head_dim) * torch.arange(0, head_dim // 2, device=inputs.device, dtype=torch.float32)
    timescale = float(base_frequency) ** exponents
    sinusoid = positions.to(torch.float32)[..., None, None] / timescale[None, None, None, :]
    sin = torch.sin(sinusoid).to(dtype)
    cos = torch.cos(sinusoid).to(dtype)
    first_half, second_half = inputs.chunk(2, dim=-1)
    first_part = first_half * cos - second_half * sin
    second_part = second_half * cos + first_half * sin
    return torch.cat((first_part, second_part), dim=-1)


def packed_attention_mask(segment_ids: torch.Tensor, positions: torch.Tensor | None = None,
                          sliding_window: int | None = None) -> torch.Tensor:
    """Causal, same-segment mask; padding queries attend to themselves.

    Mirrors `packed_attention_mask` from the V4.10.1 runner. When a local
    sliding window is given, keys must also satisfy |pos_q - pos_k| < window
    (Gemma `create_sliding_mask`).
    """
    length = segment_ids.shape[-1]
    same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
    causal = torch.arange(length, device=segment_ids.device)[:, None] >= torch.arange(
        length, device=segment_ids.device
    )[None, :]
    valid = segment_ids >= 0
    allowed = same_segment & causal[None, :, :] & valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(length, dtype=torch.bool, device=segment_ids.device)[None, :, :]
    allowed = allowed | ((~valid)[:, :, None] & eye)
    if sliding_window is not None and positions is not None:
        distance = positions[:, :, None] - positions[:, None, :]
        allowed = allowed & (distance.abs() < sliding_window)
    return allowed


class Attention(nn.Module):
    def __init__(self, config: Gemma3Config, local: bool):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.local = local
        self.q_proj = nn.Linear(config.embed_dim, config.num_heads * config.head_dim, bias=False)
        self.kv_proj = nn.Linear(config.embed_dim, 2 * config.num_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_heads * config.head_dim, config.embed_dim, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.rms_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_eps)
        self.base_frequency = config.local_base_frequency if local else config.global_base_frequency
        self.query_scale = config.head_dim ** -0.5

    def forward(self, x: torch.Tensor, positions: torch.Tensor,
                segment_mask: torch.Tensor | None) -> torch.Tensor:
        dtype = x.dtype
        batch, length, _ = x.shape
        q = F.linear(x, self.q_proj.weight.to(dtype)).view(batch, length, self.num_heads, self.head_dim)
        kv = F.linear(x, self.kv_proj.weight.to(dtype)).view(batch, length, 2, self.num_kv_heads, self.head_dim)
        k, v = kv[:, :, 0], kv[:, :, 1]
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, positions, self.base_frequency) * self.query_scale
        k = apply_rope(k, positions, self.base_frequency)

        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)  # [B, KV, L, D]
        v = v.transpose(1, 2)
        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        # Mask is computed once in the model (for the layer's local/global type).
        logits = torch.matmul(q, k.transpose(-1, -2))
        if segment_mask is not None:
            logits = logits.masked_fill(~segment_mask[:, None, :, :], -1.0e30)
        probs = torch.softmax(logits.float(), dim=-1).to(dtype)
        encoded = torch.matmul(probs, v)
        encoded = encoded.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)
        return F.linear(encoded.to(dtype), self.o_proj.weight.to(dtype))


class FeedForward(nn.Module):
    def __init__(self, config: Gemma3Config):
        super().__init__()
        # gating_einsum shape (2, hidden_dim, features), transpose_gating_einsum=True
        self.gating = nn.Parameter(torch.empty(2, config.hidden_dim, config.embed_dim))
        self.linear = nn.Parameter(torch.empty(config.hidden_dim, config.embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        gate = torch.einsum("bld,nhd->blnh", x, self.gating.to(dtype))
        activations = F.gelu(gate[..., 0, :], approximate="tanh") * gate[..., 1, :]
        return F.linear(activations, self.linear.to(dtype).transpose(0, 1))


class Block(nn.Module):
    def __init__(self, config: Gemma3Config, local: bool):
        super().__init__()
        self.pre_attention_norm = RMSNorm(config.embed_dim, config.rms_eps)
        self.attn = Attention(config, local)
        self.post_attention_norm = RMSNorm(config.embed_dim, config.rms_eps)
        self.pre_ffw_norm = RMSNorm(config.embed_dim, config.rms_eps)
        self.mlp = FeedForward(config)
        self.post_ffw_norm = RMSNorm(config.embed_dim, config.rms_eps)

    def forward(self, x: torch.Tensor, positions: torch.Tensor,
                segment_mask: torch.Tensor | None) -> torch.Tensor:
        normalized = self.pre_attention_norm(x)
        attn_output = self.attn(normalized, positions, segment_mask)
        attn_output = self.post_attention_norm(attn_output)
        x = x + attn_output
        ff_input = self.pre_ffw_norm(x)
        ff_output = self.mlp(ff_input)
        ff_output = self.post_ffw_norm(ff_output)
        return x + ff_output


class Gemma3_270M(nn.Module):
    def __init__(self, config: Gemma3Config, seed: int = 42):
        super().__init__()
        self.config = config
        self.input_embedding = nn.Parameter(torch.empty(config.vocab_size, config.embed_dim))
        self.layers = nn.ModuleList(
            Block(config, local=(kind == "local")) for kind in config.layer_attention_types()
        )
        self.final_norm = RMSNorm(config.embed_dim, config.rms_eps)
        self._initialize(seed)

    def _initialize(self, seed: int) -> None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for parameter in self.parameters():
                if parameter.ndim == 1:
                    parameter.fill_(1.0)
                else:
                    parameter.normal_(mean=0.0, std=0.01, generator=generator)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor,
                segment_ids: torch.Tensor) -> torch.Tensor:
        # Compute dtype is chosen by the caller via `set_compute_dtype`; default
        # to FP32 unless the training loop enables BF16 compute.
        dtype = torch.bfloat16 if getattr(self, "_compute_dtype", None) == torch.bfloat16 else torch.float32
        table = self.input_embedding.to(dtype)
        x = F.embedding(tokens, table) * math.sqrt(self.config.embed_dim)
        global_mask = packed_attention_mask(segment_ids)
        local_mask = packed_attention_mask(segment_ids, positions, self.config.sliding_window)
        for block in self.layers:
            mask = local_mask if block.attn.local else global_mask
            x = block(x, positions, mask)
        x = self.final_norm(x)
        logits = F.linear(x, table)
        return logits

    def set_compute_dtype(self, dtype: torch.dtype | None) -> None:
        self._compute_dtype = dtype

    def parameter_summary(self) -> dict:
        total = sum(parameter.numel() for parameter in self.parameters())
        embedding = self.input_embedding.numel()
        backbone = total - embedding
        tied_tables = 1 if tuple(self.input_embedding.shape) == (self.config.vocab_size, self.config.embed_dim) else 0
        return {
            "total_parameters": total,
            "embedding_parameters": embedding,
            "transformer_and_norm_parameters": backbone,
            "tied_tables": tied_tables,
            "tied_projection": "same input_embedding table used for decode (F.linear(x, table))",
            "embedding_shape": list(self.input_embedding.shape),
            "parameter_count_matches": (
                total == EXPECTED_TOTAL_PARAMETERS
                and backbone == EXPECTED_BACKBONE_PARAMETERS
                and tied_tables == 1
            ),
            "all_fp32_master_weights": all(parameter.dtype == torch.float32 for parameter in self.parameters()),
        }

    def initial_backbone_digest(self) -> str:
        digest = hashlib.sha256()
        for name, parameter in sorted(self.named_parameters()):
            if name == "input_embedding":
                continue
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
        return digest.hexdigest()


def exponential_parameter_count(config: Gemma3Config) -> int:
    """Analytic parameter count for a config (used by tests)."""
    per_layer = (
        4 * config.embed_dim  # 4 RMSNorm weights
        + 2 * config.head_dim  # q_norm + k_norm
        + config.embed_dim * config.num_heads * config.head_dim  # q
        + 2 * config.embed_dim * config.num_kv_heads * config.head_dim  # kv
        + config.num_heads * config.head_dim * config.embed_dim  # o
        + 2 * config.hidden_dim * config.embed_dim  # gating
        + config.hidden_dim * config.embed_dim  # linear
    )
    return per_layer * config.num_layers + config.embed_dim


def verify_native_protocol() -> dict:
    """Check packed mask causality/segments/padding against the V4.10.1 fixture."""
    import time

    started = time.monotonic()
    segments = torch.tensor([[0, 0, 1, 1, -1]], dtype=torch.int32)
    actual = packed_attention_mask(segments)[0]
    expected = torch.tensor(
        [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]],
        dtype=torch.bool,
    )
    passed = bool(torch.equal(actual, expected))
    if not passed:
        raise ValueError("Packed attention mask failed causal/segment/padding verification.")
    return {"passed": passed, "seconds": time.monotonic() - started,
            "attention": "native dense exact softmax", "mask_verified": passed}
