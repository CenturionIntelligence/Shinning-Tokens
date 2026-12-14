"""V4.10.1 deepseek_v41 protocol constants, kept identical to the notebook CONFIG."""

from __future__ import annotations

import copy
import time
from pathlib import Path

from . import v4101_reference as ref

# Exact CONFIG from gemma_270m_colab_v5e1_V4_10_1__deepseek_v41.ipynb (cell 7).
PROTOCOL_CONFIG = {
    "experiment": "GEM-COLAB-V4.10.1-deepseek_v41",
    "version": "V4.10.1",
    "implementation_revision": "V4.10.1-all-lab-native-coverage-1",
    "requirement_prefix": "V4.10.1-deepseek_v41",
    "model_id": "google/gemma-3-270m",
    "tokenizer_reference": "deepseek-ai/DeepSeek-V4.1-Flash",
    "tokenizer_revision": "314113f8a7dadb388215396ba5fbee2c610a04d6",
    "sequence_length": 1024,
    "local_batch_per_chip": 3,
    "updates_per_dispatch": 16,
    "training_seconds": 1200.0,
    "minimum_updates": 5,
    "seed": 42,
    "expected_devices": 1,
    "optimizer_label": "AdamW",
    "learning_rate": 0.0003,
    "warmup_updates": 5,
    "gradient_clip": 1.0,
    "weight_decay": 0.01,
    "compute_units_per_hour": 2.92,
    "checkpoint_kind": "weights_only",
    "profile_dispatches": 4,
    "profile_updates_per_dispatch": 8,
    "long_sequence_length": 2048,
    "memory_budget_fraction": 0.85,
    "short_phase_tokens": 3000000,
    "long_phase_tokens": 1000000,
    "long_batch_per_chip": 1,
    "batch_discovery_enabled": True,
    "discovery_start_after_updates": 1000,
    "discovery_max_updates": 256,
    "discovery_window_updates": 16,
    "safety_batch_cap": 32,
    "tokenizer_registry_id": "deepseek_v41",
}

# Pinned tokenizer asset identity (TOKENIZER_SPEC / TOKENIZER_METADATA in the runner).
TOKENIZER_FILE = ".cache/assets/deepseek_v41/tokenizer.json"
TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
TOKENIZER_REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
TOKENIZER_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
EXPECTED_BACKBONE_PARAMETERS = 100326016
EXPECTED_MODEL_ROWS = 129283
EXPECTED_TOTAL_PARAMETERS = 183067136
HIDDEN_SIZE = 640


def build_config(tokenizer_asset_directory: str | Path, *, work: str | Path, output: str | Path) -> dict:
    """Return the notebook-equivalent CONFIG for prepare_cached/train."""
    config = copy.deepcopy(PROTOCOL_CONFIG)
    config["tokenizer_asset_directory"] = str(tokenizer_asset_directory)
    config["tokenizer_cache_directory"] = str(Path(output).parent.parent / "V3-tokenizers" / "deepseek_v41")
    config["notebook_start_monotonic"] = time.monotonic()
    config["setup_seconds"] = 0.0
    config["_work"] = str(work)
    config["_output"] = str(output)
    return config


def validate_protocol_config(config: dict) -> None:
    """Refuse any config that drifts from the V4.10.1 protocol."""
    ref.validate_training_config(config)
    if config["tokenizer_reference"] != TOKENIZER_REPO or config["tokenizer_revision"] != TOKENIZER_REVISION:
        raise ValueError("This pilot is pinned to one Tokenizer Lab entry.")
    if config["model_id"] != "google/gemma-3-270m":
        raise ValueError("This pilot is pinned to the Gemma-3 270M backbone.")
    if config["learning_rate"] != 0.0003 or config["weight_decay"] != 0.01 or config["warmup_updates"] != 5:
        raise ValueError("Optimizer constants differ from V4.10.1.")
