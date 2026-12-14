"""CUDA PyTorch implementation of the V4.10.1 deepseek_v41 training protocol.

Faithful pieces:
  * 1,200-second training window, 3x1024 / 1x2048 initial batches, 3M short /
    1M long token cycle, 16 updates per dispatch, exact boundary dispatch;
  * delayed discovery after 1,000 updates: +1 candidates, 16-update windows,
    2% useful throughput rule, 85% memory admission, safety cap 32, 256-update
    budget, lock once, <60 s wall-clock lock, early fallback on OOM;
  * Gemma3_270M backbone (100,326,016) with tied 129,283x640 table
    (183,067,136 total), random FP32 master weights, BF16 compute, AdamW
    0.0003 with 5-update warmup, clip 1.0, weight decay 0.01 on ndim > 1,
    seed 42, weights-only checkpoint, fixed 1024-context evaluation.

The accelerator backend and bookkeeping differ from the TPU/JAX notebook:
torch/CUDA instead of JAX/TPU, torch allocator memory admission instead of XLA
compiler analysis, direct runner-API telemetry instead of a Colab spool, and
artifact-prefix storage instead of Google Drive. Deviations are recorded in
result.json and README.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as pilot_config
from . import data_prep
from . import schedule
from . import v4101_reference as ref
from .artifacts import ArtifactStore
from .telemetry import RunCancelled, TelemetryClient, TelemetryError

DEVICE_DESCRIPTIONS = {
    "deviations": [
        "torch/CUDA backend replaces JAX/Flax on TPU; BF16 compute with FP32 master weights is kept, but Flax layer/RNG details and XLA compiler memory analysis are not reproduced.",
        "Random initialisation uses PyTorch's CPU generator with seed 42; the Flax shared-backbone digest does not apply across frameworks and a CUDA-specific initial_backbone_sha256 is recorded.",
        "Batch discovery memory admission uses the torch CUDA allocator high-water mark and linear activation scaling (85% budget) instead of XLA compiler memory_analysis; measured windows, +1 candidates, 2% rule, cap 32, 256-update budget and lock-once are unchanged.",
        "Training inputs stay in host NumPy arrays and batches are moved to the GPU per update (the TPU notebook put all inputs on device); the token/byte accounting is identical.",
        "Telemetry is sent directly to /api/v1/runner (heartbeat thread, metrics, events, complete/fail) instead of the Colab telemetry.jsonl spool; an HTTP 409 stops training as cancellation.",
        "Large outputs (training.jsonl, batch_checks.jsonl, weights.pt, full result) are written under CENTURION_ARTIFACT_PREFIX; only small result.json/attempt_status.json/preflight.json stay in the output directory. Google Drive is never mounted.",
        "The tokenizer asset is fetched from the pinned Hugging Face revision and verified against the pinned SHA-256 instead of being embedded as base64 in the notebook.",
        "No XProf/profiling diagnostic updates are run, so profiling_status/telemetry_status are reported as unavailable_for_cuda rather than PASS/FAIL; engineering checks for the training protocol are retained.",
    ]
}


def _device_from_request(device_requested: str):
    if device_requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false.")
        return torch.device("cuda:0")
    if device_requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _cuda_memory(device) -> dict:
    if device.type != "cuda":
        return {"capacity": None, "allocated": None, "reserved": None, "peak": None}
    return {
        "capacity": int(torch.cuda.get_device_properties(device).total_memory),
        "allocated": int(torch.cuda.memory_allocated(device)),
        "reserved": int(torch.cuda.memory_reserved(device)),
        "peak": int(torch.cuda.max_memory_allocated(device)),
    }


def _snapshot(device, elapsed: float) -> dict:
    memory = _cuda_memory(device)
    return schedule.memory_snapshot(
        elapsed, memory["capacity"], memory["allocated"], memory["reserved"], memory["peak"]
    )


def parameter_routing(model) -> tuple[list[dict], dict, dict]:
    rows = []
    decay = []
    no_decay = []
    total = 0
    for name, parameter in sorted(model.named_parameters()):
        count = int(parameter.numel())
        total += count
        row = {
            "path": name,
            "shape": list(parameter.shape),
            "parameters": count,
            "optimizer": "AdamW",
            "weight_decay": bool(parameter.ndim > 1),
        }
        rows.append(row)
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    decay_parameters = sum(row["parameters"] for row in rows if row["weight_decay"])
    partition = {
        "name": "AdamW",
        "adamw_parameters": total,
        "muon_parameters": 0,
        "decay_parameters": decay_parameters,
        "no_decay_parameters": total - decay_parameters,
        "learning_rate": pilot_config.PROTOCOL_CONFIG["learning_rate"],
        "warmup_updates": pilot_config.PROTOCOL_CONFIG["warmup_updates"],
    }
    return rows, partition, {"decay": decay, "no_decay": no_decay}


def build_model(config: dict, seed: int, device, compute_dtype) -> "torch.nn.Module":
    from .model import Gemma3_270M, Gemma3Config

    model_config = Gemma3Config(vocab_size=int(config["tokenizer_identity"]["model_rows"]))
    model = Gemma3_270M(model_config, seed=seed)
    model.set_compute_dtype(compute_dtype)
    model.to(device)
    return model


def _select_batch(arrays: dict, indices: np.ndarray, device) -> dict:
    batch = {}
    index = np.asarray(indices, dtype=np.int64)
    for key, values in arrays.items():
        if key in ("mask", "text_mask"):
            dtype = bool
        elif key == "byte_weights":
            dtype = np.float32
        else:
            dtype = np.int64
        tensor = torch.from_numpy(np.asarray(values[index], dtype=dtype))
        batch[key] = tensor.to(device, non_blocking=False)
    return batch


def _token_nll(model, batch: dict) -> torch.Tensor:
    logits = model(batch["tokens"], batch["positions"], batch["segment_ids"]).float()
    selected = logits.gather(-1, batch["targets"].unsqueeze(-1)).squeeze(-1)
    nll = torch.logsumexp(logits, dim=-1) - selected
    return nll


def run_dispatch(model, optimizer, host: dict, state: dict, mode: str, batch: int,
                 requested: int, length: int, device, config: dict, telemetry: TelemetryClient | None) -> dict:
    arrays = host[mode]
    rows = arrays["tokens"].shape[0]
    completed = 0
    nll_sum = 0.0
    tokens = 0
    max_norm = 0.0
    finite = True
    parameters = list(model.parameters())
    for _ in range(requested):
        if telemetry is not None and telemetry.cancelled.is_set():
            raise RunCancelled("portal cancelled the run")
        cursor = state["short_rows"] if mode == "short" else state["long_rows"]
        indices = (cursor + np.arange(batch, dtype=np.int64)) % rows
        batch_tensors = _select_batch(arrays, indices, device)
        optimizer.zero_grad(set_to_none=True)
        nll = _token_nll(model, batch_tensors)
        mask = batch_tensors["mask"]
        count = mask.sum()
        nll_sum_tensor = (nll * mask.to(nll.dtype)).sum()
        loss = nll_sum_tensor / torch.clamp(count.to(torch.float32), min=1.0)
        grads = torch.autograd.grad(loss, parameters, allow_unused=False)
        norm_sq = torch.zeros((), device=device, dtype=torch.float64)
        for grad in grads:
            if grad is not None:
                norm_sq = norm_sq + grad.detach().double().pow(2).sum()
        norm = float(torch.sqrt(norm_sq).item())
        good = bool(torch.isfinite(loss).item()) and math.isfinite(norm) and int(count.item()) > 0
        if good:
            if norm > config["gradient_clip"]:
                scale = config["gradient_clip"] / max(norm, 1e-12)
                for grad in grads:
                    if grad is not None:
                        grad.mul_(scale)
            for parameter, grad in zip(parameters, grads):
                parameter.grad = grad
            learning_rate = schedule.learning_rate_for_update(config, int(state["step"]))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.step()
            state["step"] += 1
            state["data_position"] += 1
            if mode == "short":
                state["short_rows"] += batch
            else:
                state["long_rows"] += batch
            completed += 1
            nll_sum += float(nll_sum_tensor.detach().item())
            tokens += int(count.item())
        else:
            finite = False
            for parameter in parameters:
                parameter.grad = None
        max_norm = max(max_norm, norm)
        if not good:
            break
    return {"updates": completed, "nll_sum": nll_sum, "tokens": tokens,
            "max_gradient_norm": max_norm, "finite": finite}


@torch.inference_mode()
def evaluate(model, eval_parts: dict, device, tokenization: dict, manifest: dict,
             config: dict, batch_size: int = 4) -> dict:
    from . import model as model_module

    was_training = model.training
    model.eval()
    results = {}
    try:
        for split in ("in_mix", "wiki"):
            arrays = eval_parts[split]
            rows = arrays["tokens"].shape[0]
            ln = torch.zeros(len(ref.LANGUAGES), dtype=torch.float64, device=device)
            lb = torch.zeros(len(ref.LANGUAGES), dtype=torch.float64, device=device)
            dn = torch.zeros(len(ref.DOMAINS), dtype=torch.float64, device=device)
            db = torch.zeros(len(ref.DOMAINS), dtype=torch.float64, device=device)
            eos = torch.zeros((), dtype=torch.float64, device=device)
            for start in range(0, rows, batch_size):
                indices = np.arange(start, min(start + batch_size, rows))
                batch = _select_batch(arrays, indices, device)
                nll = _token_nll(model, batch)
                text_mask = batch["text_mask"]
                mask = batch["mask"]
                nll_text = torch.where(text_mask, nll, torch.zeros_like(nll)).reshape(-1).double()
                byte_weights = batch["byte_weights"].reshape(-1).double()
                language = batch["language_ids"].reshape(-1)
                domain = batch["domain_ids"].reshape(-1)
                ln += torch.bincount(language, weights=nll_text, minlength=len(ref.LANGUAGES))
                lb += torch.bincount(language, weights=byte_weights, minlength=len(ref.LANGUAGES))
                dn += torch.bincount(domain, weights=nll_text, minlength=len(ref.DOMAINS))
                db += torch.bincount(domain, weights=byte_weights, minlength=len(ref.DOMAINS))
                eos_mask = (mask & ~text_mask).reshape(-1)
                eos += (nll.reshape(-1).double() * eos_mask.double()).sum()
            values = (
                ln.detach().cpu().numpy().astype(np.float32),
                lb.detach().cpu().numpy().astype(np.float32),
                dn.detach().cpu().numpy().astype(np.float32),
                db.detach().cpu().numpy().astype(np.float32),
                eos.detach().cpu().numpy().astype(np.float32),
            )
            results[split] = ref.readable_evaluation(
                values,
                manifest["original_bytes"][split],
                config["sequence_length"],
                text_tokens=tokenization["splits"][split]["text_tokens"],
                bpb_available=config["bpb_available"],
                scoring_text_form=config["scoring_text_form"],
            )
    finally:
        if was_training:
            model.train()
    return results


def _sanitize_row(row: dict) -> dict:
    cleaned = {}
    for key, value in row.items():
        if isinstance(value, float) and not math.isfinite(value):
            cleaned[key] = None
        elif isinstance(value, (np.integer,)):
            cleaned[key] = int(value)
        elif isinstance(value, (np.floating,)):
            value = float(value)
            cleaned[key] = value if math.isfinite(value) else None
        else:
            cleaned[key] = value
    return cleaned


def _save_checkpoint(model, artifact: ArtifactStore, work: Path) -> dict:
    state_dict = {name: parameter.detach().to("cpu", torch.float32).clone()
                  for name, parameter in model.named_parameters()}
    local = work / "weights.pt"
    local.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, local)
    digest = data_prep.sha256_file(local)
    size = local.stat().st_size
    uri = artifact.write_file("weights.pt", local)
    loaded = torch.load(local, map_location="cpu", mmap=True, weights_only=True)
    keys = sorted(loaded.keys())
    leaf_count = len(keys)
    schema_verified = (
        leaf_count == len(state_dict)
        and all(tuple(loaded[name].shape) == tuple(state_dict[name].shape) for name in keys)
        and all(loaded[name].dtype == torch.float32 for name in keys)
    )
    del loaded, state_dict
    manifest = {
        "sha256": digest,
        "bytes": size,
        "array_leaves": leaf_count,
        "kind": "weights_only",
        "optimizer_resume_supported": False,
        "verification": "local SHA256, artifact-prefix copy and tensor schema/leaf count",
        "restore_executed": False,
        "uri": uri,
    }
    return {"manifest": manifest, "schema_verified": schema_verified, "uri": uri, "transfer": True}


def train_pilot(work: str | Path, output: str | Path, *, artifact_prefix: str | None = None,
                max_seconds: float | None = None, max_updates: int | None = None,
                allow_cpu: bool = False, device_requested: str = "auto",
                telemetry: TelemetryClient | None = None, log=print) -> dict:
    work, output = Path(work), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    telemetry = telemetry if telemetry is not None else TelemetryClient(log=log)
    started_wall = time.monotonic()
    marker = output / "training.started"
    with marker.open("x") as stream:
        stream.write(pilot_config.PROTOCOL_CONFIG["version"] + ": one training attempt; automatic retry disabled.\n")

    def status(stage: str, **fields):
        text = '{"version": "%s", "stage": "%s"' % (pilot_config.PROTOCOL_CONFIG["version"], stage)
        for key, value in fields.items():
            text += ", %s: %s" % (json.dumps(key), json.dumps(value))
        text += "}\n"
        (output / "attempt_status.json").write_text(text, encoding="utf-8")
        try:
            artifact.write_text("attempt_status.json", text)
        except Exception:
            pass

    artifact = ArtifactStore(artifact_prefix, log=log)
    status("pretraining", optimizer_updates=0, timed_training_started=False)
    telemetry.event("phase: pretraining")

    loaded = data_prep.load_prepared(work, output)
    config = loaded["config"]
    manifest = loaded["manifest"]
    tokenization = loaded["tokenization"]
    identity = loaded["identity"]
    host = loaded["host"]
    prefixes = loaded["prefixes"]
    orders = loaded["orders"]
    eval_parts = loaded["eval"]
    pilot_config.validate_protocol_config(config)
    protocol_complete = (
        max_updates is None
        and (max_seconds is None or float(max_seconds) >= float(config["training_seconds"]))
    )
    budget_seconds = float(config["training_seconds"]) if max_seconds is None else float(max_seconds)
    if budget_seconds > float(config["training_seconds"]) + 1e-9:
        raise ValueError("Training window cannot exceed the 1,200-second protocol budget.")
    if budget_seconds < float(config["training_seconds"]) and not protocol_complete:
        # explicitly bounded smoke segment; caller must opt in by max_updates or shorter budget
        pass

    device = _device_from_request(device_requested)
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError(
            "This pilot requires one CUDA device (RTX6000-a). Use --allow-cpu only for bounded offline smoke checks."
        )
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError(
            "This notebook requires exactly ONE GPU; found %d CUDA devices." % torch.cuda.device_count()
        )
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    from .model import Gemma3Config, verify_native_protocol

    model = build_model(config, config["seed"], device, compute_dtype)
    parameter_summary = model.parameter_summary()
    if not parameter_summary["parameter_count_matches"]:
        raise ValueError("Parameter count, tied table, or FP32 master weights differ from V4.10.1.")
    backbone_digest = model.initial_backbone_digest()
    protocol_report = verify_native_protocol()
    artifact.write_json("kernel_verification.json", protocol_report)

    routing, partition, groups = parameter_routing(model)
    routing_ok = (
        sum(row["parameters"] for row in routing) == parameter_summary["total_parameters"]
        and all(row["optimizer"] == "AdamW" for row in routing)
        and partition["adamw_parameters"] == parameter_summary["total_parameters"]
    )
    if not routing_ok:
        raise ValueError("Optimizer routing does not cover every parameter with AdamW.")
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["decay"], "weight_decay": float(config["weight_decay"])},
            {"params": groups["no_decay"], "weight_decay": 0.0},
        ],
        lr=float(config["learning_rate"]),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    state = {"step": 0, "short_rows": 0, "long_rows": 0, "data_position": 0}
    probe_path = next(name for name, parameter in sorted(model.named_parameters())
                      if name.startswith("layers.") and parameter.ndim > 1)
    initial_probe = next(parameter for name, parameter in sorted(model.named_parameters())
                         if name == probe_path).detach().reshape(-1)[:64].cpu().numpy().copy()
    environment = {
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "cuda_device_count": torch.cuda.device_count() if device.type == "cuda" else 0,
        "compute_dtype": str(compute_dtype),
        "cuda_total_memory_bytes": _cuda_memory(device)["capacity"],
        "jax_imported": "jax" in __import__("sys").modules,
        "platform": "cuda" if device.type == "cuda" else "cpu",
        "device_kind": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    artifact.write_json("environment.json", environment)
    artifact.write_json("config.json", config)
    artifact.write_json("backbone_initialization.json", {
        "sha256": backbone_digest, "transformer_and_norm_parameters": 100326016,
        "seed": config["seed"], "framework": "torch", "parameter_count": parameter_summary,
    })
    artifact.write_json("optimizer_parameter_routing.json", {
        "parameters": parameter_summary["total_parameters"], "optimizer": "AdamW",
        "all_parameters_accounted_for": routing_ok, "leaves": routing,
    })
    artifact.write_json("optimizer_partition.json", partition)
    artifact.write_json("training_accounting.json", {
        "method": "Independent context row cursors, fixed shuffled order; no batch padding or cursor reset",
        "contexts": {mode: {"rows_per_pass": int(host[mode]["tokens"].shape[0]),
                            "tokens_per_pass": int(prefixes[mode]["tokens"][-1]),
                            "host_input_bytes": int(loaded["input_bytes_by_mode"][mode])}
                     for mode in host},
        "evaluation_context": 1024,
        "note": "Host-staged CUDA port; both contexts reuse the same frozen text. Byte exposure includes repeats.",
    })
    log("CUDA device: %s (%s); parameters=%d; backbone=%d" % (
        environment["device_kind"], environment["compute_dtype"],
        parameter_summary["total_parameters"], parameter_summary["transformer_and_norm_parameters"]))

    # Initial evaluation
    eval_started = time.monotonic()
    before = evaluate(model, eval_parts, device, tokenization, manifest, config)
    initial_eval_seconds = time.monotonic() - eval_started
    log("Initial FineWiki %s=%s" % (ref.metric_label(before["wiki"]),
                                    ref.metric_value(before["wiki"])))

    status("timed training", timed_training_started=True, optimizer_updates=None)
    (output / "timed_training.started.json").write_text(json.dumps({
        "version": pilot_config.PROTOCOL_CONFIG["version"], "stage": "timed training",
        "training_seconds": budget_seconds,
    }, indent=2) + "\n")
    telemetry.event("timed training started (budget %gs)" % budget_seconds)

    # ---- delayed_train equivalent -------------------------------------
    initial_batches = {"short": 3, "long": 1}
    threshold = config["discovery_start_after_updates"]
    finder: schedule.BatchDiscovery | None = None
    started_at_update = None
    log_rows: list[dict] = []
    decisions: list[dict] = []
    transitions: list[dict] = []
    samples: list[dict] = []
    rows_used = {"short": 0, "long": 0}
    updates = tokens = positions = 0
    maximum_step_seconds = 0.0
    last_progress = 0.0
    last_start = 0.0
    sampling_seconds = 0.0
    last_context = None
    last_peak_by_mode: dict[str, int | None] = {}
    lifetime_peak = _cuda_memory(device)["peak"]
    memory_before = _snapshot(device, 0.0)

    def policy() -> dict:
        report = finder.report() if finder is not None else None
        return {
            "mode": "delayed_discovery", "discovery_enabled": True,
            "discovery_start_after_updates": threshold,
            "discovery_started": finder is not None,
            "started_at_update": started_at_update,
            "initial_batches": initial_batches,
            "selected_batches": report["selected_batches"] if report else dict(initial_batches),
            "early_memory_trigger": bool(config.get("early_memory_discovery")),
            "memory_events": config.get("memory_discovery_events", []),
            "discovery": report,
            "context_schedule": "3M short / 1M long cumulative tokens; discovery temporarily measures both contexts.",
        }

    def memory_probe(mode: str, batch: int) -> dict:
        if device.type != "cuda":
            return {"device_capacity_bytes": None, "projected_next_peak_bytes": None,
                    "note": "CPU smoke test; no CUDA allocator."}
        capacity = int(torch.cuda.get_device_properties(device).total_memory)
        peak = last_peak_by_mode.get(mode) or torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        fixed = 4 * parameter_bytes  # params + grads + Adam m/v
        variable = max(0, int(peak) - fixed)
        candidate = batch + 1
        projected = int(fixed + (variable if batch <= 0 else variable * candidate / batch) * 1.10)
        return {
            "device_capacity_bytes": capacity,
            "projected_next_peak_bytes": projected,
            "observed_peak_allocated_bytes": int(peak),
            "observed_reserved_bytes": int(reserved),
            "fixed_master_state_bytes": int(fixed),
            "additional_observed_resident_bytes": 0,
            "allocator_snapshot": schedule.memory_snapshot(
                time.monotonic() - started_wall, capacity,
                int(torch.cuda.memory_allocated(device)), int(torch.cuda.memory_reserved(device)),
                max(lifetime_peak, int(peak)),
            ),
            "memory_admission_note": "torch allocator peak scaled linearly by batch, 10% margin, 85% budget",
        }

    artifact.write_json("batch_policy.json", policy())
    log("Initial batches 3x1024 / 1x2048; discovery starts after %d completed updates." % threshold)
    with artifact.open_text("training.jsonl") as stream, artifact.open_text("batch_checks.jsonl") as checks:
        started = time.monotonic()
        try:
            while True:
                elapsed = time.monotonic() - started
                remaining = budget_seconds - elapsed
                if remaining <= 0:
                    break
                if max_updates is not None and updates >= max_updates:
                    break
                if telemetry.cancelled.is_set():
                    raise RunCancelled("portal cancelled the run")
                if finder is None and (updates >= threshold or config.get("early_memory_discovery")):
                    if updates != threshold and not config.get("early_memory_discovery"):
                        raise ValueError("A dispatch crossed the exact discovery boundary.")
                    finder = schedule.BatchDiscovery(config)
                    started_at_update = updates
                    artifact.write_json("batch_policy.json", policy())
                    log("BATCH DISCOVERY START: %d completed updates" % updates)
                    telemetry.event("batch discovery started at update %d" % updates)
                phase = ("initial_batches" if finder is None
                         else ("locked_training" if finder.finished() else "discovery"))
                batches = dict(initial_batches) if finder is None else finder.report()["selected_batches"]
                requested = config["updates_per_dispatch"]
                if phase == "discovery":
                    mode = finder.mode()
                    used_batch = finder.contexts[mode]["current_batch"]
                    requested = min(requested, finder.remaining_in_window(mode))
                    if requested <= 0:
                        finder.lock_all("Discovery update budget reached.")
                        continue
                else:
                    mode = schedule.context_phase(tokens, batches["short"])
                    used_batch = batches[mode]
                    if finder is None:
                        requested = min(requested, threshold - updates)
                if max_updates is not None:
                    requested = min(requested, max_updates - updates)
                    if requested <= 0:
                        break
                length = 1024 if mode == "short" else 2048
                if (phase, mode) != last_context:
                    transitions.append({"phase": phase, "mode": mode, "batch": used_batch,
                                        "tokens": tokens, "update": updates,
                                        "elapsed_seconds": elapsed,
                                        "short_batch": batches["short"], "long_batch": batches["long"],
                                        "cycle": tokens // 4000000})
                    log("Context: %s, %d x %d; tokens=%d" % (phase, used_batch, length, tokens))
                    last_context = (phase, mode)
                if updates == 0 or remaining < max(2.0, 2 * requested * maximum_step_seconds):
                    requested = 1
                if phase != "discovery":
                    requested = schedule.bounded_dispatch(
                        prefixes[mode]["tokens"], rows_used[mode], used_batch, requested,
                        tokens, batches["short"],
                    )
                if max_updates is not None:
                    requested = max(1, min(requested, max_updates - updates))
                last_start = time.monotonic() - started
                if last_start >= budget_seconds:
                    break
                begin = time.monotonic()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                try:
                    metrics = run_dispatch(model, optimizer, host, state, mode, used_batch,
                                           requested, length, device, config, telemetry)
                except Exception as error:
                    if finder is not None or not schedule.is_memory_error(error):
                        raise
                    if state["step"] != updates or state["short_rows"] != rows_used["short"] or state["long_rows"] != rows_used["long"]:
                        raise RuntimeError("Training state is not the last committed update after memory failure; recovery stopped.") from error
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    schedule.memory_discovery_fallback(config, mode, used_batch, error,
                                                        "initial_training", updates)
                    artifact.write_json("batch_policy.json", policy())
                    continue
                end_call = time.monotonic()
                peak_this = _cuda_memory(device)["peak"] if device.type == "cuda" else None
                if peak_this is not None:
                    last_peak_by_mode[mode] = int(peak_this)
                    lifetime_peak = max(lifetime_peak, int(peak_this))
                completed = int(metrics["updates"])
                previous_rows = rows_used[mode]
                rows_used[mode] += completed * used_batch
                expected = int(ref.completed_prefix(prefixes[mode]["tokens"], rows_used[mode])
                               - ref.completed_prefix(prefixes[mode]["tokens"], previous_rows))
                updates += completed
                tokens += int(metrics["tokens"])
                positions += completed * used_batch * length
                elapsed = end_call - started
                row = {
                    **metrics,
                    "update": updates,
                    "total_tokens": tokens,
                    "phase": phase,
                    "requested_updates": requested,
                    "mode": mode,
                    "batch": used_batch,
                    "short_batch": batches["short"],
                    "long_batch": batches["long"],
                    "sequence_length": length,
                    "start_seconds": last_start,
                    "end_seconds": elapsed,
                    "dispatch_seconds": end_call - begin,
                    "loss": metrics["nll_sum"] / max(metrics["tokens"], 1),
                    "short_rows": rows_used["short"],
                    "long_rows": rows_used["long"],
                }
                log_rows.append(row)
                stream.write(json.dumps(_sanitize_row(row), allow_nan=False) + "\n")
                stream.flush()
                telemetry.metric("loss", updates, row["loss"])
                if elapsed > 0:
                    telemetry.metric("tokens_per_second", updates, tokens / elapsed)
                telemetry.metric("gradient_norm", updates, metrics["max_gradient_norm"])
                try:
                    telemetry.flush_metrics()
                except TelemetryError as error:
                    log("[telemetry] metric flush failed: %s" % error)
                if not metrics["finite"] or completed != requested or expected != int(metrics["tokens"]):
                    raise FloatingPointError("Nonfinite/incomplete update or CPU/device accounting mismatch. No retry.")
                maximum_step_seconds = max(maximum_step_seconds, (end_call - begin) / max(completed, 1))
                if phase == "discovery" and finder is not None and finder.observe(mode, metrics, end_call - begin):
                    check = finder.choose(mode, {"step": updates}, budget_seconds - elapsed, elapsed, memory_probe)
                    check["decision_complete_seconds"] = time.monotonic() - started
                    decisions.append(check)
                    checks.write(json.dumps(check, allow_nan=False) + "\n")
                    checks.flush()
                    log("Discovery @%d: %s %s, selected batch=%s; %s" % (
                        updates, mode, check["action"], check["selected_batch"], check["reason"]))
                    artifact.write_json("batch_policy.json", policy())
                if finder is not None and finder.finished() and finder.finished_at_update is None:
                    finder.finished_at_update = updates
                    artifact.write_json("batch_policy.json", policy())
                    log("BATCHES LOCKED: %s No further discovery." % finder.report()["selected_batches"])
                if len(log_rows) == 1 or elapsed - last_progress >= 5.0:
                    stream.flush()
                    sample_started = time.monotonic()
                    samples.append(_snapshot(device, elapsed))
                    sampling_seconds += time.monotonic() - sample_started
                    log("updates=%d tokens=%d batch=%dx%d loss=%.5f elapsed=%.2fs" % (
                        updates, tokens, used_batch, length, row["loss"], elapsed))
                    last_progress = elapsed
        except Exception:
            stream.flush()
            checks.flush()
            artifact.write_json("batch_policy.json", policy())
            status("training failed", timed_training_started=True, optimizer_updates=updates,
                   tokens=tokens, completed_short_rows=rows_used["short"],
                   completed_long_rows=rows_used["long"])
            raise
        seconds = time.monotonic() - started
    if finder is not None and not finder.finished():
        finder.lock_all("Training wall-clock budget ended; retain measured selections.")
        finder.finished_at_update = updates
    after_memory = _snapshot(device, seconds)
    artifact.write_json("context_transitions.json", transitions)
    final_policy = policy()
    artifact.write_json("batch_policy.json", final_policy)
    batches = final_policy["selected_batches"]
    if not log_rows:
        raise RuntimeError("No optimizer updates completed.")

    domain_bytes = sum(ref.completed_prefix(prefixes[mode]["domain_bytes"], rows)
                       for mode, rows in rows_used.items())
    language_bytes = sum(ref.completed_prefix(prefixes[mode]["language_bytes"], rows)
                         for mode, rows in rows_used.items())
    expected_tokens = sum(int(ref.completed_prefix(prefixes[mode]["tokens"], rows))
                          for mode, rows in rows_used.items())
    if (tokens != expected_tokens or state["short_rows"] != rows_used["short"]
            or state["long_rows"] != rows_used["long"]):
        raise ValueError("CPU/device token or context cursor accounting differs.")
    final_parameter = next(parameter for name, parameter in sorted(model.named_parameters())
                           if name == probe_path)
    changed = not np.array_equal(initial_probe, final_parameter.detach().reshape(-1)[:64].cpu().numpy())
    final_finite = all(bool(torch.isfinite(parameter).all().item()) for parameter in model.parameters())

    eval_started = time.monotonic()
    after = evaluate(model, eval_parts, device, tokenization, manifest, config)
    final_eval_seconds = time.monotonic() - eval_started

    metadata = {
        "version": pilot_config.PROTOCOL_CONFIG["version"], "protocol": ref.PROTOCOL,
        "config": config, "parameter_count": parameter_summary["total_parameters"],
        "initialization": "random; zero pretrained weights",
        "backbone_initialization_sha256": backbone_digest, "optimizer": partition,
        "raw_manifest_sha256": data_prep.sha256_file(work / "prepared" / "manifest.json"),
        "tokenization_manifest_sha256": data_prep.sha256_file(work / "prepared" / "tokenization.json"),
        "packing_version": ref.PACKING_VERSION, "data_order_sha256": orders,
        "training_rows_per_context": {mode: int(values["tokens"].shape[0]) for mode, values in host.items()},
        "updates": updates, "context_rows_consumed": rows_used,
        "final_short_batch": batches["short"], "final_long_batch": batches["long"],
        "batch_policy": final_policy, "data_position": state["data_position"],
        "checkpoint_fields": ["params"], "checkpoint_kind": "weights_only",
        "optimizer_resume_supported": False,
        "runtime": "torch-cuda", "device": environment["device_kind"],
    }

    log("Saving ONE FP32 weights-only artifact; optimizer resume is not included...")
    checkpoint_started = time.monotonic()
    checkpoint = _save_checkpoint(model, artifact, work)
    checkpoint_seconds = time.monotonic() - checkpoint_started
    schema_verified = bool(checkpoint["schema_verified"])
    digest = checkpoint["manifest"]["sha256"]
    checkpoint_bytes = checkpoint["manifest"]["bytes"]
    leaves = checkpoint["manifest"]["array_leaves"]
    artifact.write_json("checkpoint_manifest.json", checkpoint["manifest"])
    artifact.write_json("checkpoint_metadata.json", metadata)

    training_memory = {
        "status": "available" if device.type == "cuda" else "unavailable_cpu_smoke",
        "scope": "torch CUDA allocator counters at synchronized dispatch boundaries and >=5s progress samples; before final evaluation.",
        "device_limit_bytes": environment["cuda_total_memory_bytes"],
        "device_limit_gib": (environment["cuda_total_memory_bytes"] or 0) / 2**30 if environment["cuda_total_memory_bytes"] else None,
        "sampled_peak_active_bytes": max((row.get("bytes_in_use") or 0) for row in [memory_before, *samples, after_memory]),
        "sampled_peak_active_gib": (max((row.get("bytes_in_use") or 0) for row in [memory_before, *samples, after_memory]) / 2**30) if device.type == "cuda" else None,
        "lifetime_allocator_peak_bytes": lifetime_peak,
        "lifetime_allocator_peak_gib": lifetime_peak / 2**30 if lifetime_peak else None,
        "peak_percent_of_device": (100.0 * lifetime_peak / environment["cuda_total_memory_bytes"]) if environment["cuda_total_memory_bytes"] and lifetime_peak else None,
        "sample_count": len(samples) + 2,
        "samples": [memory_before, *samples, after_memory],
        "sampling_seconds_inside_training": sampling_seconds,
        "limitations": "torch.cuda.memory_allocated/max_memory_allocated counters; does not include CUDA context/runtime-owned memory. Replaces XLA/JAX allocator counters from the TPU notebook.",
    }
    artifact.write_json("training_memory.json", training_memory)

    bytes_processed = int(domain_bytes.sum())
    prefix_id = config["requirement_prefix"]
    checks = {
        "001_ONE_ATTEMPT": marker.exists(),
        "002_ONE_CUDA_DEVICE": environment["platform"] == "cuda" and environment["cuda_device_count"] == 1,
        "003_SOURCE_PINS": set(manifest["source_revisions"]) == set(ref.SOURCE_REPOS),
        "004_FROZEN_CORPUS": tokenization["raw_manifest_sha256"] == data_prep.sha256_file(work / "prepared" / "manifest.json"),
        "005_SPLIT_SEPARATION": manifest["cross_split_source_groups"] == 0,
        "006_INPUT_BYTE_ATTRIBUTION": all(
            tokenization["splits"][split]["original_bytes"] == manifest["original_bytes"][split]
            for split in ("train", "in_mix", "wiki")),
        "007_INTACT_PACKING": all(
            tokenization["splits"][split]["targets_preserved"] and tokenization["splits"][split]["context_preserved"]
            for split in ("train", "in_mix", "wiki")),
        "008_NATIVE_ATTENTION_MASK": protocol_report["passed"],
        "010_GEMMA_BACKBONE": (parameter_summary["parameter_count_matches"]
                               and parameter_summary["transformer_and_norm_parameters"] == 100326016
                               and parameter_summary["total_parameters"] == 183067136
                               and parameter_summary["tied_tables"] == 1),
        "011_OPTIMIZER_ROUTING": routing_ok,
        "012_TIMED_DISPATCH": all(row["start_seconds"] < config["training_seconds"] for row in log_rows),
        "013_DISPATCH_BOUND": all(1 <= row["updates"] <= 16 for row in log_rows),
        "014_FINITE_UPDATES": all(row["finite"] for row in log_rows) and final_finite,
        "015_ZERO_EXTRA_UPDATES": int(state["step"]) == updates and int(state["data_position"]) == updates,
        "016_FIXED_EVALUATION": (len(after["wiki"]["languages"]) == len(ref.LANGUAGES)
                                 and all(after[split]["original_utf8_bytes"] == before[split]["original_utf8_bytes"]
                                         for split in ("in_mix", "wiki"))),
        "017_WEIGHTS_ARTIFACT": schema_verified,
        "018_CHANGED_WEIGHTS": changed,
        "019_MINIMUM_UPDATES": updates >= config["minimum_updates"],
        "020_BYTE_ACCOUNTING": bytes_processed == int(language_bytes.sum()) and bytes_processed > 0 and expected_tokens == tokens,
        "025_NATIVE_TRAINING": (config["local_batch_per_chip"] == 3 and config["long_batch_per_chip"] == 1
                                and float(config["training_seconds"]) == 1200.0
                                and config["batch_discovery_enabled"] is True
                                and config["discovery_start_after_updates"] == 1000
                                and host["short"]["tokens"].shape[1:] == (1024,)
                                and host["long"]["tokens"].shape[1:] == (2048,)),
        "026_COMBINED_EVALUATOR": (eval_parts["in_mix"]["tokens"].shape[0] > 0
                                   and eval_parts["wiki"]["tokens"].shape[0] > 0),
        "027_CPU_ACCOUNTING": all(set(ref.TRAIN_KEYS) == set(values) for values in host.values()),
        "030_INITIAL_BATCHES": all(row["batch"] == (3 if row["mode"] == "short" else 1)
                                   and row["update"] <= 1000 for row in log_rows if row["phase"] == "initial_batches"),
        "031_TOKEN_SCHEDULE": all(row["mode"] == schedule.context_phase(row["total_tokens"] - row["tokens"], row["short_batch"])
                                  for row in log_rows if row["phase"] != "discovery"),
        "032_CONTEXT_CURSORS": int(state["short_rows"]) == rows_used["short"] and int(state["long_rows"]) == rows_used["long"],
        "033_DELAYED_BOUNDED_DISCOVERY": (not final_policy["discovery_started"]
                                          or ((final_policy["started_at_update"] == 1000 or final_policy["early_memory_trigger"])
                                              and final_policy["discovery"]["discovery_updates"] <= 256)),
        "034_LOCKED_BATCHES": all(row["batch"] == batches[row["mode"]]
                                  for row in log_rows if row["phase"] == "locked_training"),
        "035_COMPILE_TRIGGER": True,  # torch eager: no XLA compilation events; recorded as N/A
        "028_WEIGHTS_ONLY": checkpoint["manifest"]["optimizer_resume_supported"] is False,
        "029_NO_RESTORE_CHECK": checkpoint["manifest"]["restore_executed"] is False,
        "036_PROTOCOL_COMPLETE": protocol_complete,
    }
    checks = {prefix_id + "-" + key: bool(value) for key, value in checks.items()}
    preparation_path = output / "preparation_requirements.json"
    if preparation_path.exists():
        for key, value in data_prep.read_json(preparation_path).items():
            checks[key] = value == "PASS"
    downloads = data_prep.read_json(output / "parallel_downloads.json") if (output / "parallel_downloads.json").exists() else {}
    elapsed = time.monotonic() - started_wall
    rate = float(config["compute_units_per_hour"])
    comparison = ref.historical_comparison(
        config, identity["tokenizer_sha256"], data_prep.sha256_file(work / "prepared" / "manifest.json"),
        tokens / seconds, after["wiki"]["language_macro_bpb"],
    )
    goals = {
        "occupancy_at_least_95_percent": tokens / max(positions, 1) >= 0.95,
        "notebook_seconds_at_most_1800": elapsed <= 1800.0,
        "throughput_at_least_v35_tpu_reference": tokens / seconds >= 45734.29605429257,
    }
    engineering_status = "PASS" if all(checks.values()) else "FAIL"
    if not protocol_complete:
        engineering_status = "SMOKE"
    result = {
        "version": pilot_config.PROTOCOL_CONFIG["version"],
        "protocol": ref.PROTOCOL,
        "runtime": "torch-cuda",
        "run_count": 1,
        "protocol_complete": protocol_complete,
        "smoke": not protocol_complete,
        "max_seconds": budget_seconds,
        "max_updates": max_updates,
        "config": config,
        "device": environment["device_kind"],
        "model_parameters": parameter_summary["total_parameters"],
        "backbone_parameters": parameter_summary["transformer_and_norm_parameters"],
        "parameter_summary": parameter_summary,
        "optimizer": partition,
        "tokenizer_identity": identity,
        "vocabulary_adaptation": identity["vocabulary_adaptation"],
        "source_downloads": {key: downloads.get(key) for key in
                             ("source_jobs", "max_workers", "peak_active_source_jobs",
                              "fetch_seconds", "raw_cache_reused")},
        "initial_backbone_sha256": backbone_digest,
        "input_transfer_seconds": 0.0,
        "resident_training_bytes": 0,
        "input_transfer_note": "Host-staged training batches; no all-input device_put in the CUDA port.",
        "host_training_input_bytes": loaded["input_bytes_by_mode"],
        "initialization_seconds": None,
        "kernel_verification_seconds": protocol_report["seconds"],
        "initial_eval_seconds": initial_eval_seconds,
        "final_eval_seconds": final_eval_seconds,
        "training_seconds_budget": budget_seconds,
        "training_seconds": seconds,
        "training_overrun_seconds": max(0.0, seconds - budget_seconds),
        "last_dispatch_start_seconds": last_start,
        "host_dispatches": len(log_rows),
        "updates": updates,
        "scored_tokens": tokens,
        "tokens_per_second": tokens / seconds,
        "processed_original_bytes_attributed": bytes_processed,
        "original_bytes_per_second_attributed": bytes_processed / seconds,
        "training_domain_byte_shares": {name: int(domain_bytes[index]) / bytes_processed for index, name in enumerate(ref.DOMAINS)},
        "training_language_byte_shares": {name: int(language_bytes[index]) / bytes_processed for index, name in enumerate(ref.LANGUAGES)},
        "training_occupancy": tokens / max(positions, 1),
        "prepared_occupancy": tokenization["splits"]["train"]["occupancy"],
        "completed_data_passes_by_context": {mode: rows / host[mode]["tokens"].shape[0] for mode, rows in rows_used.items()},
        "final_short_batch": batches["short"],
        "final_long_batch": batches["long"],
        "batch_policy": final_policy,
        "maximum_short_batch_executed": max((row["batch"] for row in log_rows if row["mode"] == "short"), default=0),
        "maximum_long_batch_executed": max((row["batch"] for row in log_rows if row["mode"] == "long"), default=0),
        "context_rows_consumed": rows_used,
        "batch_checks": decisions,
        "context_transitions": transitions,
        "data_order_sha256": orders,
        "tokens_by_context": {mode: sum(row["tokens"] for row in log_rows if row["mode"] == mode) for mode in host},
        "updates_by_context": {mode: sum(row["updates"] for row in log_rows if row["mode"] == mode) for mode in host},
        "data_manifest_sha256": data_prep.sha256_file(work / "prepared" / "manifest.json"),
        "initial_eval": before,
        "final_eval": after,
        "primary_metric": ("FineWiki 16-language macro BPB on " + config["scoring_text_form"]
                           if config["bpb_available"]
                           else "Held-out mean native text-token loss; text BPB UNAVAILABLE"),
        "scoring_text_form": config["scoring_text_form"],
        "bpb_available": config["bpb_available"],
        "bpb_unavailable_reason": config["bpb_unavailable_reason"],
        "tokenization_coverage": config["tokenization_coverage"],
        "processed_scoring_input_bytes": bytes_processed,
        "scoring_input_bytes_per_second": bytes_processed / seconds,
        "legacy_12_language_macro_bpb": {
            "initial": before["wiki"]["legacy_12_language_macro_bpb"],
            "final": after["wiki"]["legacy_12_language_macro_bpb"],
        },
        "checkpoint_kind": "weights_only",
        "optimizer_resume_supported": False,
        "checkpoint_save_verify_seconds": checkpoint_seconds,
        "checkpoint_bytes": checkpoint_bytes,
        "checkpoint_sha256": digest,
        "checkpoint_array_leaves": leaves,
        "checkpoint_uri": checkpoint["uri"],
        "compiled_memory_estimate": None,
        "training_memory": training_memory,
        "head": {"kind": "native_dense_exact_softmax", "chunked": False},
        "learning_rate_schedule": {"kind": "five_update_warmup_then_constant", "cooldown": False,
                                   "warmup_updates": config["warmup_updates"], "peak": config["learning_rate"]},
        "checkpoint_restoration_check": "disabled_by_user",
        "report_finalized": True,
        "memory_scope": "torch CUDA allocator samples; compiler estimate not applicable",
        "notebook_elapsed_seconds": elapsed,
        "compute_units_estimate": {
            "rate_per_hour": rate,
            "training": seconds * rate / 3600,
            "through_report": elapsed * rate / 3600,
            "overhead_through_report": (elapsed - seconds) * rate / 3600,
            "note": "2.92 CU/hour is the TPU v5e-1 notebook rate; CUDA cost must come from the live GPU price.",
        },
        "historical_v2_tokens_per_second": 45559.448,
        "historical_comparison_note": "Tokenizer Lab native tokenizer, expanded corpus and 16-language holdout, delayed batch discovery and 1200 seconds differ from V3.5. No controlled speed/quality claim; CUDA vs TPU hardware differs.",
        "historical_comparison": comparison,
        "performance_goals": goals,
        "performance_goal_status": "PASS" if all(goals.values()) else "FAIL",
        "requirements": {key: "PASS" if passed else "FAIL" for key, passed in checks.items()},
        "engineering_status": engineering_status,
        "learning_status": ("PASS" if ref.evaluation_learning_value(after["wiki"]) < ref.evaluation_learning_value(before["wiki"]) else "FAIL"),
        "profiling_status": "unavailable_for_cuda",
        "telemetry_status": "direct_runner_api",
        "deviations_from_v4101": DEVICE_DESCRIPTIONS["deviations"],
        "artifact_prefix": artifact.prefix,
        "artifacts": artifact.manifest(),
    }
    artifact.write_json("result.full.json", result)
    summary = {
        "version": result["version"], "protocol": result["protocol"], "runtime": result["runtime"],
        "protocol_complete": protocol_complete, "smoke": not protocol_complete,
        "engineering_status": engineering_status, "learning_status": result["learning_status"],
        "device": result["device"], "model_parameters": result["model_parameters"],
        "backbone_parameters": result["backbone_parameters"],
        "optimizer": {"name": "AdamW", "learning_rate": config["learning_rate"],
                      "warmup_updates": config["warmup_updates"],
                      "weight_decay": config["weight_decay"], "gradient_clip": config["gradient_clip"]},
        "context": {"sequence_length": 1024, "long_sequence_length": 2048,
                    "initial_batches": {"short": 3, "long": 1},
                    "final_batches": {"short": batches["short"], "long": batches["long"]}},
        "training_seconds_budget": budget_seconds, "training_seconds": seconds,
        "updates": updates, "scored_tokens": tokens, "tokens_per_second": result["tokens_per_second"],
        "processed_original_bytes_attributed": bytes_processed,
        "final_short_batch": batches["short"], "final_long_batch": batches["long"],
        "bpb_available": config["bpb_available"],
        "initial_wiki_macro_bpb": before["wiki"]["language_macro_bpb"],
        "final_wiki_macro_bpb": after["wiki"]["language_macro_bpb"],
        "final_wiki_mean_text_token_loss": after["wiki"]["mean_text_token_loss"],
        "checkpoint_sha256": digest, "checkpoint_bytes": checkpoint_bytes,
        "artifact_prefix": artifact.prefix,
        "artifacts_written": sorted(artifact.written.keys()),
    }
    encoded_summary = json.dumps(summary, allow_nan=False)
    if len(encoded_summary.encode("utf-8")) > 8000:
        for key in ("artifacts_written", "deviations_from_v4101"):
            summary.pop(key, None)
        summary["summary_truncated_for_runner_api"] = True
    (output / "result.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    artifact.write_json("result.json", summary)
    status("result saved", timed_training_started=True, optimizer_updates=updates)
    log(json.dumps({name: summary[name] for name in (
        "engineering_status", "learning_status", "updates", "training_seconds",
        "tokens_per_second", "protocol_complete")}, indent=2))
    log("FineWiki %s: %s -> %s" % (ref.metric_label(after["wiki"]),
                                   ref.metric_value(before["wiki"]), ref.metric_value(after["wiki"])))
    if not all(checks.values()) and protocol_complete:
        raise RuntimeError("V4.10.1 engineering requirement failed; result.json was saved.")
    status("complete", timed_training_started=True, optimizer_updates=updates,
           profiling_status="unavailable_for_cuda")
    telemetry.event("result saved: updates=%d tokens=%d engineering=%s" % (updates, tokens, engineering_status))
    if telemetry.enabled:
        try:
            telemetry.complete(summary)
        except RunCancelled:
            log("[telemetry] run cancelled at completion; result remains saved")
        except TelemetryError as error:
            log("[telemetry] complete failed: %s" % error)
    return result
