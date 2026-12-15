"""Offline checks for the Nebius Phase 0 CUDA deepseek_v41 pilot.

These tests exercise the protocol config, schedule/discovery state machine,
telemetry client, artifact prefix writes, and (when torch is installed) the
torch Gemma3_270M port. They never download corpora or require a GPU.
"""

from __future__ import annotations

import ast
import copy
import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = ROOT / "deploy" / "nebius" / "cuda-pilot"


def load(module_name: str):
    if str(PILOT_ROOT) not in sys.path:
        sys.path.insert(0, str(PILOT_ROOT))
    return importlib.import_module("nebius_cuda_pilot." + module_name)


def test_protocol_config_is_faithful_to_v4101():
    config = load("config")
    value = config.PROTOCOL_CONFIG
    assert value["version"] == "V4.10.1"
    assert value["tokenizer_reference"] == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert value["tokenizer_revision"] == "314113f8a7dadb388215396ba5fbee2c610a04d6"
    assert value["sequence_length"] == 1024
    assert value["long_sequence_length"] == 2048
    assert value["local_batch_per_chip"] == 3
    assert value["long_batch_per_chip"] == 1
    assert value["updates_per_dispatch"] == 16
    assert value["training_seconds"] == 1200.0
    assert value["minimum_updates"] == 5
    assert value["learning_rate"] == 0.0003
    assert value["warmup_updates"] == 5
    assert value["gradient_clip"] == 1.0
    assert value["weight_decay"] == 0.01
    assert value["seed"] == 42
    assert value["batch_discovery_enabled"] is True
    assert value["discovery_start_after_updates"] == 1000
    assert value["discovery_max_updates"] == 256
    assert value["discovery_window_updates"] == 16
    assert value["safety_batch_cap"] == 32
    assert value["memory_budget_fraction"] == 0.85
    assert value["tokenizer_registry_id"] == "deepseek_v41"
    assert config.EXPECTED_BACKBONE_PARAMETERS == 100326016
    assert config.EXPECTED_MODEL_ROWS == 129283
    assert config.EXPECTED_TOTAL_PARAMETERS == 183067136
    built = config.build_config("/tmp/tokenizer", work="/work/run", output="/work/run/output")
    config.validate_protocol_config(built)
    broken = copy.deepcopy(built)
    broken["learning_rate"] = 0.001
    with pytest.raises(ValueError):
        config.validate_protocol_config(broken)


def test_no_top_level_jax_tpu_or_colab_imports():
    forbidden = ("jax", "jaxlib", "flax", "optax", "gemma", "google.colab")
    files = sorted((PILOT_ROOT / "nebius_cuda_pilot").glob("*.py"))
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert not name.startswith(forbidden), f"{path.name} imports {name} at module level"
    requirements = (PILOT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for package in ("jax", "jaxlib", "flax", "optax", "gemma", "google-colab"):
        assert f"\n{package}==" not in requirements
    dockerfile = (PILOT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:" in dockerfile
    assert "ENTRYPOINT" in dockerfile
    assert "USER pilot" in dockerfile


def test_schedule_phase_lr_and_bounded_dispatch():
    schedule = load("schedule")
    config = load("config").PROTOCOL_CONFIG
    assert schedule.context_phase(0) == "short"
    assert schedule.context_phase(2_999_999) == "short"
    assert schedule.context_phase(3_000_000) == "long"
    assert schedule.context_phase(4_000_000) == "short"
    assert schedule.learning_rate_for_update(config, 0) == 0.0
    assert schedule.learning_rate_for_update(config, 1) == pytest.approx(0.00006)
    assert schedule.learning_rate_for_update(config, 4) == pytest.approx(0.00024)
    assert schedule.learning_rate_for_update(config, 5) == pytest.approx(0.0003)
    assert schedule.learning_rate_for_update(config, 100) == pytest.approx(0.0003)
    import numpy as np

    row_tokens = np.full(10_000, 1024, dtype=np.int64)
    prefix = np.concatenate(([0], np.cumsum(row_tokens)))
    tokens_before_boundary = 3_000_000 - 3072
    assert schedule.bounded_dispatch(prefix, 0, 3, 16, tokens_before_boundary, 3) == 1
    assert schedule.bounded_dispatch(prefix, 0, 3, 16, 0, 3) == 16


def test_delayed_batch_discovery_state_machine():
    schedule = load("schedule")
    config = copy.deepcopy(load("config").PROTOCOL_CONFIG)
    finder = schedule.BatchDiscovery(config)
    assert finder.mode() == "short"
    assert finder.contexts["short"]["current_batch"] == 3
    assert finder.contexts["long"]["current_batch"] == 1

    def probe(mode: str, batch: int) -> dict:
        return {"device_capacity_bytes": 1000, "projected_next_peak_bytes": 100}

    def measure(mode: str, seconds: float) -> None:
        tokens = 3 * 1024 if mode == "short" else 1 * 2048
        for _ in range(16):
            assert finder.observe(mode, {"updates": 1, "tokens": tokens}, seconds / 16) is (_ >= 15)

    measure("short", 1.0)
    check = finder.choose("short", {"step": 1000}, remaining_seconds=500.0, elapsed=10.0, memory_probe=probe)
    assert check["action"] == "increase"
    assert finder.contexts["short"]["current_batch"] == 4
    assert check["selected_batch"] == 3
    assert finder.mode() == "long"
    measure("long", 1.0)
    check = finder.choose("long", {"step": 1016}, remaining_seconds=500.0, elapsed=20.0, memory_probe=probe)
    assert check["action"] == "increase"
    assert finder.contexts["long"]["current_batch"] == 2
    assert finder.mode() == "short"
    # Same token count over twice the time => throughput falls; lock at 3, keep 3.
    measure("short", 2.0)
    check = finder.choose("short", {"step": 1032}, remaining_seconds=500.0, elapsed=40.0, memory_probe=probe)
    assert check["action"] == "lock"
    assert finder.contexts["short"]["selected_batch"] == 3
    assert "2%" in finder.contexts["short"]["lock_reason"]
    assert finder.updates == 48

    capped = schedule.BatchDiscovery(config)
    capped.updates = 256
    measure_capped = capped.observe("short", {"updates": 16, "tokens": 16 * 3 * 1024}, 1.0)
    assert measure_capped is True
    check = capped.choose("short", {"step": 1256}, remaining_seconds=500.0, elapsed=1.0, memory_probe=probe)
    assert check["action"] == "lock"
    assert capped.finished() is True

    low_time = schedule.BatchDiscovery(config)
    measure_low = low_time.observe("short", {"updates": 16, "tokens": 16 * 3 * 1024}, 1.0)
    assert measure_low is True
    check = low_time.choose("short", {"step": 1000}, remaining_seconds=30.0, elapsed=1.0, memory_probe=probe)
    assert low_time.finished() is True
    assert check["action"] == "lock"

    cap = schedule.BatchDiscovery(config)
    cap.contexts["short"]["current_batch"] = 32
    cap.observe("short", {"updates": 16, "tokens": 16 * 32 * 1024}, 1.0)
    check = cap.choose("short", {"step": 1000}, remaining_seconds=500.0, elapsed=1.0, memory_probe=probe)
    assert check["action"] == "lock"
    assert "safety cap" in cap.contexts["short"]["lock_reason"].lower()

    no_memory = schedule.BatchDiscovery(config)
    no_memory.observe("short", {"updates": 16, "tokens": 16 * 3 * 1024}, 1.0)
    check = no_memory.choose(
        "short",
        {"step": 1000},
        remaining_seconds=500.0,
        elapsed=1.0,
        memory_probe=lambda mode, batch: {"device_capacity_bytes": None, "projected_next_peak_bytes": None},
    )
    assert check["action"] == "lock"


class _RunnerHandler(BaseHTTPRequestHandler):
    calls: ClassVar[list[dict]] = []
    status_code = 200

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).calls.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": body,
            }
        )
        payload = json.dumps({"ok": True, "status": "running"}).encode("utf-8")
        self.send_response(type(self).status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # pragma: no cover - quiet test server
        return None


def _start_runner_server():
    _RunnerHandler.calls = []
    _RunnerHandler.status_code = 200
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RunnerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_runner_telemetry_client_paths_and_409_cancellation():
    telemetry = load("telemetry")
    server, base_url = _start_runner_server()
    token = "tr_" + "a" * 64
    try:
        client = telemetry.TelemetryClient(base_url=base_url, token=token, heartbeat_seconds=60, log=lambda *a: None)
        assert client.enabled
        client.heartbeat(status="running", message="session ready")
        client.event("training started")
        client.metric("loss", 3, 1.25)
        client.metric("loss", 4, float("nan"))
        client.metric("tokens_per_second", 4, 0.0)
        client.flush_metrics()
        client.complete({"updates": 3, "final_loss": 1.25})
        paths = [call["path"] for call in _RunnerHandler.calls]
        assert paths == [
            "/api/v1/runner/heartbeat",
            "/api/v1/runner/events",
            "/api/v1/runner/metrics",
            "/api/v1/runner/complete",
        ]
        assert all(call["authorization"] == "Bearer " + token for call in _RunnerHandler.calls)
        assert _RunnerHandler.calls[0]["body"]["status"] == "running"
        assert _RunnerHandler.calls[1]["body"] == {"kind": "phase", "message": "training started"}
        points = _RunnerHandler.calls[2]["body"]["points"]
        assert [point["metric_name"] for point in points] == ["loss", "tokens_per_second"]
        assert _RunnerHandler.calls[3]["body"]["result"]["updates"] == 3

        _RunnerHandler.calls = []
        _RunnerHandler.status_code = 409
        cancelled = telemetry.TelemetryClient(base_url=base_url, token=token, heartbeat_seconds=60, log=lambda *a: None)
        with pytest.raises(telemetry.RunCancelled):
            cancelled.heartbeat()
        assert cancelled.cancelled.is_set()
        with pytest.raises(telemetry.RunCancelled):
            cancelled.event("after cancellation")

        oversized = {f"key{index}": "x" * 1000 for index in range(20)}
        payload = client._terminal_result(oversized)
        assert len(json.dumps(payload).encode("utf-8")) <= telemetry.RESULT_BYTES_LIMIT
    finally:
        server.shutdown()
        server.server_close()


def test_artifact_prefix_store_local_writes(tmp_path):
    artifacts = load("artifacts")
    with pytest.raises(artifacts.ArtifactError):
        artifacts.ArtifactStore("")
    prefix = tmp_path / "run-artifacts"
    store = artifacts.ArtifactStore(str(prefix))
    uri = store.write_json("result.json", {"status": "ok"})
    assert uri == str(prefix / "result.json")
    assert json.loads((prefix / "result.json").read_text())["status"] == "ok"
    with store.open_text("training.jsonl") as stream:
        stream.write('{"update": 1}\n')
    assert (prefix / "training.jsonl").read_text() == '{"update": 1}\n'
    source = tmp_path / "weights.pt"
    source.write_bytes(b"weights")
    target = store.write_file("weights.pt", source)
    assert Path(target).read_bytes() == b"weights"
    manifest = store.manifest()
    assert set(manifest["files"]) == {"result.json", "training.jsonl", "weights.pt"}
    assert manifest["files"]["weights.pt"]["bytes"] == 7
    store.write_json("small.json", {"a": 1}, compact=True)
    assert (prefix / "small.json").read_text() == '{"a":1}\n'


def test_cli_rejects_unbounded_or_out_of_range_smoke_args(tmp_path):
    cli = load("cli")
    base = ["--work-dir", str(tmp_path / "work"), "--artifact-prefix", str(tmp_path / "artifacts")]
    assert cli.main(["--phase", "preflight", "--max-seconds", "1201", *base]) == 2
    assert cli.main(["--phase", "preflight", "--max-updates", "0", *base]) == 2
    assert cli.main(["--phase", "preflight", "--allow-cpu", *base]) == 2


def test_torch_gemma3_270m_parameter_count_and_tiny_forward():
    torch = pytest.importorskip("torch")
    model_module = load("model")
    config_module = load("config")
    full_config = model_module.Gemma3Config()
    backbone = model_module.exponential_parameter_count(full_config)
    assert backbone == config_module.EXPECTED_BACKBONE_PARAMETERS
    assert backbone + full_config.vocab_size * full_config.embed_dim == config_module.EXPECTED_TOTAL_PARAMETERS
    assert model_module.verify_native_protocol()["passed"] is True
    small_config = model_module.Gemma3Config(
        vocab_size=128,
        embed_dim=64,
        hidden_dim=128,
        num_heads=2,
        head_dim=32,
        num_kv_heads=1,
        num_layers=2,
        sliding_window=4,
    )
    model = model_module.Gemma3_270M(small_config, seed=1)
    summary = model.parameter_summary()
    assert summary["total_parameters"] == (
        model_module.exponential_parameter_count(small_config) + small_config.vocab_size * small_config.embed_dim
    )
    assert summary["tied_tables"] == 1
    tokens = torch.randint(0, 128, (2, 8))
    positions = torch.arange(8).expand(2, 8).contiguous()
    segment_ids = torch.tensor([[0, 0, 0, 1, 1, 1, -1, -1], [0, 1, 1, 1, 2, 2, 2, 2]])
    logits = model(tokens, positions, segment_ids)
    assert tuple(logits.shape) == (2, 8, 128)
    loss = logits.float().logsumexp(-1).mean()
    loss.backward()
    norm = torch.sqrt(sum((parameter.grad**2).sum() for parameter in model.parameters()))
    assert torch.isfinite(norm)
    model.set_compute_dtype(torch.bfloat16)
    bf16_logits = model(tokens, positions, segment_ids)
    assert bf16_logits.dtype == torch.bfloat16
    assert torch.isfinite(bf16_logits.float()).all()


def test_torch_training_step_and_evaluation_smoke(tmp_path):
    torch = pytest.importorskip("torch")
    model_module = load("model")
    train_module = load("train")
    schedule_module = load("schedule")
    config = copy.deepcopy(load("config").PROTOCOL_CONFIG)
    small_config = model_module.Gemma3Config(
        vocab_size=256,
        embed_dim=64,
        hidden_dim=128,
        num_heads=2,
        head_dim=32,
        num_kv_heads=1,
        num_layers=2,
        sliding_window=4,
    )
    model = model_module.Gemma3_270M(small_config, seed=7)
    model.set_compute_dtype(torch.float32)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": config["weight_decay"]},
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=config["learning_rate"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    rng = __import__("numpy").random.default_rng(3)
    rows = 6
    length = 16
    host = {
        "short": {
            "tokens": rng.integers(0, 250, (rows, length)).astype("int32"),
            "targets": rng.integers(0, 250, (rows, length)).astype("int32"),
            "mask": __import__("numpy").ones((rows, length), dtype=bool),
            "positions": __import__("numpy").tile(__import__("numpy").arange(length, dtype="int32"), (rows, 1)),
            "segment_ids": __import__("numpy").zeros((rows, length), dtype="int32"),
        }
    }
    state = {"step": 0, "short_rows": 0, "long_rows": 0, "data_position": 0}
    metrics = train_module.run_dispatch(
        model, optimizer, host, state, "short", 2, 2, length, torch.device("cpu"), config, None
    )
    assert metrics["updates"] == 2
    assert metrics["finite"] is True
    assert metrics["tokens"] == 2 * 2 * length
    assert metrics["nll_sum"] > 0
    assert state == {"step": 2, "short_rows": 4, "long_rows": 0, "data_position": 2}
    assert schedule_module.learning_rate_for_update(config, 2) == pytest.approx(0.00012)

    eval_parts = {}
    for split in ("in_mix", "wiki"):
        eval_parts[split] = {
            "tokens": rng.integers(0, 250, (2, length)).astype("int32"),
            "targets": rng.integers(0, 250, (2, length)).astype("int32"),
            "mask": __import__("numpy").ones((2, length), dtype=bool),
            "positions": __import__("numpy").tile(__import__("numpy").arange(length, dtype="int32"), (2, 1)),
            "segment_ids": __import__("numpy").zeros((2, length), dtype="int32"),
            "text_mask": __import__("numpy").ones((2, length), dtype=bool),
            "byte_weights": __import__("numpy").ones((2, length), dtype="int32"),
            "language_ids": __import__("numpy").zeros((2, length), dtype="int32"),
            "domain_ids": __import__("numpy").zeros((2, length), dtype="int32"),
        }
    tokenization = {"splits": {"in_mix": {"text_tokens": 2 * length}, "wiki": {"text_tokens": 2 * length}}}
    manifest = {"original_bytes": {"in_mix": 2 * length, "wiki": 2 * length}}
    eval_config = {"sequence_length": length, "bpb_available": True, "scoring_text_form": "original"}
    report = train_module.evaluate(
        model, eval_parts, torch.device("cpu"), tokenization, manifest, eval_config, batch_size=1
    )
    assert set(report) == {"in_mix", "wiki"}
    assert report["wiki"]["bpb_status"] == "available"
    assert report["wiki"]["original_utf8_bytes"] == 2 * length


def test_memory_discovery_fallback_marks_early_discovery():
    schedule = load("schedule")
    config = copy.deepcopy(load("config").PROTOCOL_CONFIG)
    schedule.memory_discovery_fallback(config, "short", 3, RuntimeError("CUDA out of memory"), "initial_training", 0)
    assert config["early_memory_discovery"] is True
    assert config["discovery_initial_batches"]["short"] == 1
    assert config["discovery_memory_caps"]["short"] == 2
    assert config["memory_discovery_events"][0]["failed_batch"] == 3
    with pytest.raises(RuntimeError):
        schedule.memory_discovery_fallback(config, "long", 1, RuntimeError("CUDA out of memory"), "initial_training", 0)


def test_preflight_tolerates_absent_google_parent(monkeypatch):
    partial = pytest.importorskip("torch")  # noqa: F841 - torch must be imported before patching find_spec
    preflight = load("preflight")
    import importlib.util

    original = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "google" or name.startswith("google."):
            raise ModuleNotFoundError("No module named 'google'")
        if name == "jax":
            raise ModuleNotFoundError("No module named 'jax'")
        if name == "broken.module":
            raise ValueError("broken.__spec__ is None")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    assert preflight.module_available("google.colab") is False
    assert preflight.module_available("jax") is False
    assert preflight.module_available("broken.module") is False
    info = preflight.preflight("auto")
    assert info["google_colab_installed"] is False
    assert info["jax_installed"] is False
    assert info["jax_imported"] is False


def test_prepare_package_metadata_tolerates_absent_tiktoken_and_sentencepiece(monkeypatch):
    import importlib.metadata

    reference = load("v4101_reference")
    original = importlib.metadata.version

    def fake_version(name):
        if name in ("tiktoken", "sentencepiece"):
            raise importlib.metadata.PackageNotFoundError(name)
        if name == "tokenizers":
            return "0.23.3-test"
        return original(name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    assert reference.distribution_version("tiktoken") is None
    assert reference.distribution_version("sentencepiece") is None
    versions = reference.pipeline_package_versions()
    assert versions == {
        "tokenizers": "0.23.3-test",
        "tiktoken": None,
        "sentencepiece": None,
    }
