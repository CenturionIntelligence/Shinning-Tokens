"""V4.10.1 data preparation, reusing the pinned runner's pure NumPy code.

The V4.10.1 runner (`v4101_reference.py`) is a copy of
`experiments/gemma-270m-colab/v4_10_1/runners/deepseek_v41.py` at the pinned
revision. Its corpus/tokenizer preparation functions are framework independent
(NumPy + Hugging Face `datasets`/`tokenizers`); only its accelerator functions
import JAX, and they are never called here. This module never imports jax, flax,
optax, gemma or google-colab.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from . import config as pilot_config
from . import v4101_reference as ref


def sha256_file(path) -> str:
    return ref.sha256_file(path)


def read_json(path):
    return ref.read_json(path)


def write_json(path, value):
    ref.write_json(path, value)


def ensure_tokenizer_asset(asset_root: str | Path, token: str | None = None) -> Path:
    """Place the pinned deepseek_v41 tokenizer.json under asset_root.

    The notebook embeds the asset; a container fetches the same pinned file
    from Hugging Face at the pinned revision and verifies its SHA-256. A
    pre-mounted asset is accepted only when the hash matches.
    """
    root = Path(asset_root)
    destination = root / pilot_config.TOKENIZER_FILE
    if destination.exists():
        digest = sha256_file(destination)
        if digest != pilot_config.TOKENIZER_SHA256:
            raise ValueError("Existing tokenizer asset hash differs; file preserved: %s" % destination)
        return destination
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    from huggingface_hub import hf_hub_download

    cache_dir = root / "hf-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=pilot_config.TOKENIZER_REPO,
        filename="tokenizer.json",
        revision=pilot_config.TOKENIZER_REVISION,
        cache_dir=str(cache_dir),
        token=token,
    )
    payload = Path(downloaded).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != pilot_config.TOKENIZER_SHA256:
        raise ValueError("Downloaded tokenizer asset hash differs from the pinned SHA-256.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.partial")
    temporary.write_bytes(payload)
    temporary.replace(destination)
    return destination


def prepare(config: dict, work: str | Path, output: str | Path) -> dict:
    """Run the V4.10.1 corpus/tokenizer preparation into `work/prepared`."""
    work, output = Path(work), Path(output)
    pilot_config.validate_protocol_config(config)
    output.mkdir(parents=True, exist_ok=True)
    if (work / "prepared" / "resolved_config.json").exists():
        return read_json(work / "prepared" / "resolved_config.json")
    asset_root = Path(config["tokenizer_asset_directory"])
    ensure_tokenizer_asset(asset_root)
    import time

    started = time.monotonic()
    ref.prepare_cached(config, work, output)
    resolved = read_json(work / "prepared" / "resolved_config.json")
    resolved["prepare_wall_seconds"] = time.monotonic() - started
    write_json(work / "prepared" / "resolved_config.json", resolved)
    return resolved


def load_prepared(work: str | Path, output: str | Path) -> dict:
    """Verify and load the prepared corpus for CUDA training (mirrors train_pilot)."""
    work, output = Path(work), Path(output)
    data_dir = work / "prepared"
    config = read_json(data_dir / "resolved_config.json")
    pilot_config.validate_protocol_config(config)
    source_raw = Path(config["shared_directory"]) / "raw"
    ref.verify_raw(source_raw)
    if sha256_file(source_raw / "manifest.json") != config["frozen_raw_manifest_sha256"]:
        raise ValueError("Frozen original source manifest changed.")
    manifest = ref.verify_raw(Path(config["scoring_directory"]))
    tokenization = read_json(data_dir / "tokenization.json")
    identity = config["tokenizer_identity"]
    ref.validate_tokenization_manifest(
        tokenization, identity, sha256_file(data_dir / "manifest.json"), config["sequence_length"]
    )
    if tokenization["raw_manifest_sha256"] != sha256_file(data_dir / "manifest.json"):
        raise ValueError("Tokenized and raw corpus manifests differ.")

    host, orders, prefixes, context_metadata = {}, {}, {}, {}
    input_bytes_by_mode = {}
    for mode, length in (("short", 1024), ("long", 2048)):
        directory = data_dir / str(length)
        details = read_json(directory / "tokenization.json")
        ref.validate_tokenization_manifest(details, identity, sha256_file(data_dir / "manifest.json"), length)
        context_metadata[mode] = details
        if sha256_file(directory / "train.npz") != details["files"]["train.npz"]:
            raise ValueError("Training input checksum mismatch: " + mode)
        with np.load(directory / "train.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in ref.INPUT_KEYS}
        ref.validate_sequence_arrays(arrays, length, mode)
        if int(arrays["byte_weights"].sum()) != manifest["original_bytes"]["train"]:
            raise ValueError("Training byte attribution mismatch: " + mode)
        arrays, orders[mode] = ref.row_training_arrays(arrays, config["seed"])
        prefixes[mode] = ref.row_prefix_counts(arrays)
        host[mode] = {key: arrays[key] for key in ref.TRAIN_KEYS}
        input_bytes_by_mode[mode] = sum(value.nbytes for value in host[mode].values())
        del arrays

    eval_parts = {}
    for split in ("in_mix", "wiki"):
        directory = data_dir / "1024"
        name = split + ".npz"
        if sha256_file(directory / name) != tokenization["files"][name]:
            raise ValueError("Evaluation checksum mismatch: " + split)
        with np.load(directory / name, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in ref.INPUT_KEYS}
        ref.validate_sequence_arrays(arrays, 1024, split)
        if int(arrays["byte_weights"].sum()) != manifest["original_bytes"][split]:
            raise ValueError("Evaluation byte attribution mismatch: " + split)
        batch, _ = ref.batch_training_arrays(arrays, 1, config["seed"])
        eval_parts[split] = {key: value[:, 0, :] for key, value in batch.items()}
        del arrays, batch
    eval_bytes = sum(
        sum(value.nbytes for value in values.values()) for values in eval_parts.values()
    )
    return {
        "config": config,
        "manifest": manifest,
        "tokenization": tokenization,
        "identity": identity,
        "host": host,
        "prefixes": prefixes,
        "orders": orders,
        "eval": eval_parts,
        "context_metadata": context_metadata,
        "input_bytes_by_mode": input_bytes_by_mode,
        "eval_bytes": eval_bytes,
    }
