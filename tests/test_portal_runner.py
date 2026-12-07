"""Runner API transport, CLI, Colab helper and notebook instrumentation."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tokenizer_lab import cli, portal

HELPER = Path(__file__).resolve().parents[1] / "experiments/gemma-270m-colab/portal_tracking.py"
NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "experiments/gemma-270m-colab/v4_10_1/Tokenizer_Lab_V4_10_1_notebooks/notebooks"
    / "gemma_270m_colab_v5e1_V4_10_1__qwen25.ipynb"
)
RUN_TOKEN = "tr_" + "a" * 64


class _RunnerHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw or b"{}")

    def do_POST(self):
        body = self._read()
        self.server.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        if self.headers.get("Authorization") != f"Bearer {self.server.token}":
            self._send(401, {"error": {"code": "unauthorized", "message": "The run token is not valid."}})
            return
        if self.server.finished:
            self._send(
                409,
                {"error": {"code": "conflict", "message": "The run has already finished with the status 'cancelled'."}},
            )
            return
        if self.server.fail_next:
            self.server.fail_next -= 1
            self._send(500, {"error": {"code": "internal_error", "message": "boom"}})
            return
        path = self.path
        if path == "/api/v1/runner/heartbeat":
            self._send(200, {"ok": True, "status": body.get("status") or "running"})
        elif path == "/api/v1/runner/metrics":
            self._send(200, {"ok": True, "accepted": len(body.get("points") or [])})
        elif path == "/api/v1/runner/events":
            self._send(200, {"ok": True, "status": "running"})
        elif path == "/api/v1/runner/complete":
            self._send(200, {"ok": True, "status": "completed"})
        elif path == "/api/v1/runner/fail":
            self._send(200, {"ok": True, "status": "failed"})
        else:
            self._send(404, {"error": {"code": "not_found", "message": f"no route for {path}"}})


class FakeRunner(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _RunnerHandler)
        self.token = RUN_TOKEN
        self.requests: list[dict] = []
        self.fail_next = 0
        self.finished = False


@pytest.fixture
def fake_runner():
    server = FakeRunner()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def runner_url(server: FakeRunner) -> str:
    return f"http://127.0.0.1:{server.server_port}{portal.RUNNER_PATH}"


def runner_config(server: FakeRunner, tmp_path: Path, **overrides) -> portal.RunnerConfig:
    values = {
        "runner_url": runner_url(server),
        "token": RUN_TOKEN,
        "timeout": 2.0,
        "retries": 2,
        "backoff": 0.0,
        "queue_path": tmp_path / "runner-queue.jsonl",
    }
    values.update(overrides)
    return portal.RunnerConfig(**values)


def export_runner_env(monkeypatch, server: FakeRunner, tmp_path: Path) -> None:
    monkeypatch.setenv(portal.RUNNER_TOKEN_ENV, RUN_TOKEN)
    monkeypatch.setenv(portal.RUNNER_URL_ENV, runner_url(server))
    monkeypatch.setenv(portal.RUNNER_QUEUE_ENV, str(tmp_path / "runner-queue.jsonl"))
    monkeypatch.setenv(portal.RUNNER_RUN_ID_ENV, "trn_fake")


def _load_helper():
    spec = importlib.util.spec_from_file_location("portal_tracking", HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_result() -> dict:
    return {
        "version": "V4.10.1",
        "engineering_status": "PASS",
        "learning_status": "PASS",
        "performance_goal_status": "PASS",
        "profiling_status": "PASS",
        "telemetry_status": "PARTIAL",
        "bpb_available": True,
        "bpb_unavailable_reason": None,
        "scoring_text_form": "original UTF-8",
        "training_seconds": 1200.5,
        "updates": 4231,
        "scored_tokens": 13_000_000,
        "tokens_per_second": 10_832.0,
        "initial_eval": {
            "wiki": {"language_macro_bpb": 2.31, "mean_text_token_loss": 1.601},
            "in_mix": {"pooled_bpb": 2.1},
        },
        "final_eval": {
            "wiki": {"language_macro_bpb": 1.941, "mean_text_token_loss": 1.345},
            "in_mix": {"pooled_bpb": 1.8},
        },
        "huge": "x" * 9000,
    }


# -- transport ---------------------------------------------------------------


def test_runner_client_posts_each_endpoint(fake_runner, tmp_path):
    client = portal.RunnerClient(runner_config(fake_runner, tmp_path))
    assert client.heartbeat(status="running", message="started", colab_runtime_id="runtimes/abc") == {
        "ok": True,
        "status": "running",
    }
    assert client.metrics([{"metric_name": "finewiki_bpb", "step": 1200, "value": 1.941}])["accepted"] == 1
    assert client.event("phase", "training")["ok"] is True
    assert client.complete({"bpb": 1.941})["status"] == "completed"
    assert client.fail("timeout")["status"] == "failed"

    paths = [request["path"] for request in fake_runner.requests]
    assert paths == [
        "/api/v1/runner/heartbeat",
        "/api/v1/runner/metrics",
        "/api/v1/runner/events",
        "/api/v1/runner/complete",
        "/api/v1/runner/fail",
    ]
    heartbeat = fake_runner.requests[0]
    assert heartbeat["headers"]["Authorization"] == f"Bearer {RUN_TOKEN}"
    assert heartbeat["body"] == {"status": "running", "message": "started", "colab_runtime_id": "runtimes/abc"}
    point = fake_runner.requests[1]["body"]["points"][0]
    assert point["metric_name"] == "finewiki_bpb" and point["step"] == 1200 and point["value"] == 1.941
    assert point["ts"].endswith("Z")
    assert fake_runner.requests[2]["body"] == {"kind": "phase", "message": "training"}
    assert fake_runner.requests[3]["body"] == {"result": {"bpb": 1.941}}
    assert fake_runner.requests[4]["body"] == {"error": "timeout"}


def test_runner_client_rejects_bad_inputs(tmp_path):
    with pytest.raises(portal.PortalError) as error:
        portal.RunnerClient(portal.RunnerConfig(runner_url="http://127.0.0.1:1/api/v1/runner", token="")).metric(
            "loss", 1, 2.0
        )
    assert error.value.code == "unauthorized"

    client = portal.RunnerClient(portal.RunnerConfig(runner_url="http://127.0.0.1:1/api/v1/runner", token=RUN_TOKEN))
    with pytest.raises(ValueError):
        client.heartbeat(status="completed")
    with pytest.raises(ValueError):
        client.metric("loss", -1, 2.0)
    with pytest.raises(ValueError):
        client.metric("loss", 1, float("nan"))
    with pytest.raises(ValueError):
        client.complete({"blob": "x" * 9000})


def test_runner_client_retries_transient_server_error(fake_runner, tmp_path):
    fake_runner.fail_next = 1
    body = portal.RunnerClient(runner_config(fake_runner, tmp_path)).heartbeat()
    assert body["ok"] is True
    assert len(fake_runner.requests) == 2


def test_runner_client_409_means_finished(fake_runner, tmp_path):
    fake_runner.finished = True
    client = portal.RunnerClient(runner_config(fake_runner, tmp_path))
    with pytest.raises(portal.PortalError) as error:
        client.heartbeat()
    assert error.value.status == 409
    assert portal.is_run_finished(error.value)
    assert "cancelled" in str(error.value)
    assert len(fake_runner.requests) == 1


def test_runner_client_offline_queue_then_flush(fake_runner, tmp_path):
    queue_path = tmp_path / "runner-queue.jsonl"
    dead = portal.RunnerConfig(
        runner_url="http://127.0.0.1:1/api/v1/runner", token=RUN_TOKEN, timeout=0.2, retries=1, queue_path=queue_path
    )
    with pytest.raises(portal.PortalError) as error:
        portal.RunnerClient(dead).metric("loss", 1, 2.0)
    assert error.value.code == "unreachable"
    assert portal.RunnerClient(dead).pending() == 1

    client = portal.RunnerClient(runner_config(fake_runner, tmp_path))
    assert client.flush() == {"flushed": 1, "failed": 0, "remaining": 0}
    assert fake_runner.requests[-1]["path"] == "/api/v1/runner/metrics"


def test_runner_flush_drops_finished_run(fake_runner, tmp_path):
    client = portal.RunnerClient(runner_config(fake_runner, tmp_path))
    client.enqueue("/complete", {})
    fake_runner.finished = True
    assert client.flush() == {"flushed": 0, "failed": 1, "remaining": 0}


# -- CLI ---------------------------------------------------------------------


def test_cli_runner_commands(fake_runner, monkeypatch, capsys, tmp_path):
    export_runner_env(monkeypatch, fake_runner, tmp_path)
    cli.main(["runs", "runner", "heartbeat", "--status", "running", "--message", "notebook started"])
    assert json.loads(capsys.readouterr().out)["status"] == "running"
    cli.main(["runs", "runner", "metric", "--name", "finewiki_bpb", "--step", "1200", "--value", "1.941"])
    assert json.loads(capsys.readouterr().out)["accepted"] == 1
    cli.main(["runs", "runner", "event", "--kind", "phase", "--message", "training"])
    assert json.loads(capsys.readouterr().out)["ok"] is True
    cli.main(["runs", "runner", "complete", "--result", '{"bpb": 1.941}'])
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    cli.main(["runs", "runner", "fail", "--error", "timeout"])
    assert json.loads(capsys.readouterr().out)["status"] == "failed"

    paths = [request["path"] for request in fake_runner.requests]
    assert paths == [
        "/api/v1/runner/heartbeat",
        "/api/v1/runner/metrics",
        "/api/v1/runner/events",
        "/api/v1/runner/complete",
        "/api/v1/runner/fail",
    ]
    assert fake_runner.requests[3]["body"] == {"result": {"bpb": 1.941}}


def test_cli_runner_dry_run_makes_no_request(fake_runner, monkeypatch, capsys, tmp_path):
    export_runner_env(monkeypatch, fake_runner, tmp_path)
    cli.main(["runs", "runner", "metric", "--name", "loss", "--step", "1", "--value", "2.0", "--dry-run"])
    output = json.loads(capsys.readouterr().out)
    assert output["dry_run"] is True
    assert output["url"].endswith("/api/v1/runner/metrics")
    assert fake_runner.requests == []


def test_cli_runner_requires_token(monkeypatch, capsys):
    monkeypatch.delenv(portal.RUNNER_TOKEN_ENV, raising=False)
    monkeypatch.setenv(portal.RUNNER_URL_ENV, "http://127.0.0.1:1/api/v1/runner")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["runs", "runner", "heartbeat"])
    assert exit_info.value.code == 2
    assert "CENTURION_RUN_TOKEN" in json.loads(capsys.readouterr().out)["error"]


# -- Colab helper ------------------------------------------------------------


def test_colab_runner_tracker_lifecycle(fake_runner, tmp_path):
    module = _load_helper()
    tracker = module.RunnerTracker(
        token=RUN_TOKEN, runner_url=runner_url(fake_runner), queue_path=str(tmp_path / "runner-queue.jsonl")
    )
    tracker.heartbeat(status="running", message="started")
    tracker.metric("finewiki_bpb", 1200, 1.941)
    tracker.event("phase", "training")
    tracker.complete({"bpb": 1.941})
    paths = [request["path"] for request in fake_runner.requests]
    assert paths == [
        "/api/v1/runner/heartbeat",
        "/api/v1/runner/metrics",
        "/api/v1/runner/events",
        "/api/v1/runner/complete",
    ]
    assert fake_runner.requests[0]["headers"]["Authorization"] == f"Bearer {RUN_TOKEN}"


def test_colab_runner_tracker_offline_queue(fake_runner, tmp_path):
    module = _load_helper()
    queue_path = tmp_path / "runner-queue.jsonl"
    offline = module.RunnerTracker(
        token=RUN_TOKEN, runner_url="http://127.0.0.1:1/api/v1/runner", queue_path=str(queue_path)
    )
    with pytest.raises(module.PortalError):
        offline.heartbeat()
    assert offline.pending() == 1
    live = module.RunnerTracker(token=RUN_TOKEN, runner_url=runner_url(fake_runner), queue_path=str(queue_path))
    assert live.flush() == {"flushed": 1, "failed": 0, "remaining": 0}
    assert fake_runner.requests[-1]["path"] == "/api/v1/runner/heartbeat"


# -- notebook instrumentation ------------------------------------------------


def test_instrument_notebook_inserts_reporter_cells():
    module = _load_helper()
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    instrumented = module.instrument_notebook(notebook)

    assert len(instrumented["cells"]) == len(notebook["cells"]) + 2
    sources = ["".join(cell["source"]) for cell in instrumented["cells"]]
    auth = next(index for index, text in enumerate(sources) if "HF_TOKEN" in text and "userdata" in text)
    results = next(
        index for index, text in enumerate(sources) if 'result = json.loads((OUTPUT / "result.json")' in text
    )
    assert "centurion_finish" in sources[auth + 1]
    assert "centurion_finish(result)" in sources[results + 1]
    for index in (auth + 1, results + 1):
        compile(sources[index], f"<instrumented {index}>", "exec")
        assert instrumented["cells"][index]["cell_type"] == "code"
    # The original notebook is untouched and re-instrumenting is a no-op.
    assert len(notebook["cells"]) + 2 == len(instrumented["cells"])
    assert len(module.instrument_notebook(instrumented)["cells"]) == len(instrumented["cells"])
    json.dumps(instrumented)


def test_reporter_cell_reports_against_fake_runner(fake_runner, monkeypatch, tmp_path):
    module = _load_helper()
    monkeypatch.setenv(module.RUNNER_TOKEN_ENV, RUN_TOKEN)
    monkeypatch.setenv(module.RUNNER_URL_ENV, runner_url(fake_runner))
    monkeypatch.setenv(module.RUNNER_QUEUE_ENV, str(tmp_path / "runner-queue.jsonl"))
    monkeypatch.setenv(module.RUNNER_RUN_ID_ENV, "trn_fake")
    namespace: dict = {"__name__": "centurion_reporter"}
    exec(compile(module.NOTEBOOK_REPORTER_CELL, "<reporter cell>", "exec"), namespace)

    # The cell reports its first heartbeat before any training happens.
    assert fake_runner.requests[0]["path"] == "/api/v1/runner/heartbeat"
    assert fake_runner.requests[0]["body"]["status"] == "running"

    namespace["centurion_event"]("phase", "training")
    namespace["centurion_metric"]("loss", 10, 1.5)
    report = namespace["centurion_finish"](sample_result())
    assert report["status"] == "completed"
    assert namespace["_CENTURION_STOP"].is_set()

    paths = [request["path"] for request in fake_runner.requests]
    assert paths == [
        "/api/v1/runner/heartbeat",
        "/api/v1/runner/events",
        "/api/v1/runner/metrics",
        "/api/v1/runner/metrics",
        "/api/v1/runner/complete",
    ]
    final_points = fake_runner.requests[3]["body"]["points"]
    names = {(point["metric_name"], point["step"]) for point in final_points}
    assert ("finewiki_bpb", 0) in names
    assert ("finewiki_bpb", 1) in names
    assert ("mean_text_token_loss", 1) in names
    assert ("tokens_per_second", 0) in names
    summary = fake_runner.requests[4]["body"]["result"]
    assert summary["final_finewiki_bpb"] == 1.941
    assert "tokenizer" not in summary  # no CONFIG in the test namespace
    assert summary["run_id"] == "trn_fake"
    assert "huge" not in summary


def test_reporter_cell_is_noop_without_token(fake_runner, monkeypatch, tmp_path):
    module = _load_helper()
    monkeypatch.delenv(module.RUNNER_TOKEN_ENV, raising=False)
    monkeypatch.setenv(module.RUNNER_URL_ENV, runner_url(fake_runner))
    monkeypatch.setenv(module.RUNNER_QUEUE_ENV, str(tmp_path / "runner-queue.jsonl"))
    namespace: dict = {"__name__": "centurion_reporter"}
    exec(compile(module.NOTEBOOK_REPORTER_CELL, "<reporter cell>", "exec"), namespace)
    assert namespace["centurion_finish"](sample_result())["skipped"]
    assert fake_runner.requests == []


def test_instrument_notebook_requires_anchors():
    module = _load_helper()
    with pytest.raises(ValueError):
        module.instrument_notebook({"cells": [{"cell_type": "code", "source": ["print('hi')"]}]})


def test_build_suite_embeds_the_notebook_reporter():
    """build_suite.py must instrument every notebook it generates."""
    build_suite = Path(__file__).resolve().parents[1] / "experiments/gemma-270m-colab/v4_10_1/build_suite.py"
    spec = importlib.util.spec_from_file_location("build_suite_v4101", build_suite)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert callable(module.instrument_notebook)
    instrumented = module.instrument_notebook(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
    texts = ["".join(cell["source"]) for cell in instrumented["cells"]]
    assert any("centurion_finish" in text for text in texts)
