"""Portal run tracking: payloads, retries, offline queue and Colab helper."""

from __future__ import annotations

import importlib.util
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tokenizer_lab import cli, portal

HELPER = Path(__file__).resolve().parents[1] / "experiments/gemma-270m-colab/portal_tracking.py"


class _Handler(BaseHTTPRequestHandler):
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
        self.server.requests.append({"method": "POST", "path": self.path, "headers": dict(self.headers), "body": body})
        if self.server.fail_next:
            self.server.fail_next -= 1
            self._send(500, {"error": {"code": "internal_error", "message": "boom"}})
            return
        if self.path == "/api/v1/ingest/runs":
            items = body.get("runs") or []
            results = [{"index": index, "status": "created", "id": f"run_fake_{index}"} for index in range(len(items))]
            self._send(200, {"results": results, "created": len(items), "updated": 0, "unchanged": 0, "errors": 0})
        elif self.path == "/api/v1/ingest/metrics":
            points = body.get("points") or []
            results = [
                {"index": index, "status": "created", "id": f"point_fake_{index}"} for index in range(len(points))
            ]
            self._send(200, {"results": results, "created": len(points), "updated": 0, "unchanged": 0, "errors": 0})
        else:
            self._send(404, {"error": {"code": "not_found", "message": f"no route for {self.path}"}})

    def do_GET(self):
        self.server.requests.append({"method": "GET", "path": self.path, "headers": dict(self.headers), "body": None})
        path = self.path.split("?", 1)[0]
        if path == "/api/v1/runs":
            rows = self.server.run_rows
            self._send(200, {"runs": rows, "total": len(rows), "limit": 100, "offset": 0})
        elif path.startswith("/api/v1/runs/"):
            self._send(
                200, {"run": self.server.run_rows[0], "metric_names": [], "checkpoint_count": 0, "note_count": 0}
            )
        else:
            self._send(404, {"error": {"code": "not_found", "message": f"no route for {self.path}"}})


class FakePortal(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[dict] = []
        self.fail_next = 0
        self.run_rows: list[dict] = []


@pytest.fixture
def fake_portal():
    server = FakePortal()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def base_url(server: FakePortal) -> str:
    return f"http://127.0.0.1:{server.server_port}"


def config_for(server: FakePortal, tmp_path: Path, **overrides) -> portal.PortalConfig:
    values = {
        "base_url": base_url(server),
        "token": "test-token",
        "timeout": 2.0,
        "retries": 2,
        "backoff": 0.0,
        "queue_path": tmp_path / "portal-queue.jsonl",
    }
    values.update(overrides)
    return portal.PortalConfig(**values)


def run_item(source_id: str = "jais-20261206T000000Z-abcdef12") -> dict:
    return {
        "source_system": portal.SOURCE_SYSTEM,
        "source_id": source_id,
        "name": "gemma-270m-jais-pilot",
        "project": "Shinning-Tokens",
        "model_family": "gemma3-270m",
        "status": "running",
    }


def _export_env(monkeypatch, server: FakePortal, tmp_path: Path) -> None:
    monkeypatch.setenv(portal.URL_ENV, base_url(server))
    monkeypatch.setenv(portal.TOKEN_ENV, "test-token")
    monkeypatch.setenv(portal.QUEUE_ENV, str(tmp_path / "portal-queue.jsonl"))
    monkeypatch.setenv(portal.STATE_ENV, str(tmp_path / "runs"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _colab_module():
    spec = importlib.util.spec_from_file_location("portal_tracking", HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_submit_posts_run(fake_portal, monkeypatch, capsys, tmp_path):
    _export_env(monkeypatch, fake_portal, tmp_path)
    assert (
        cli.main(["runs", "submit", "--tokenizer", "jais", "--notebook", "n.ipynb", "--git-revision", "abc123"]) is None
    )
    output = json.loads(capsys.readouterr().out)

    assert output["source_id"].startswith("jais-")
    assert output["run_id"] == "run_fake_0"
    request = fake_portal.requests[-1]
    assert request["path"] == "/api/v1/ingest/runs"
    assert request["headers"]["Idempotency-Key"]
    item = request["body"]["runs"][0]
    assert item["source_system"] == "shinning-tokens"
    assert item["status"] == "running"
    assert item["git_revision"] == "abc123"
    assert item["config"]["tokenizer"] == "jais"
    assert item["config"]["notebook"] == "n.ipynb"


def test_cli_metric_and_finish(fake_portal, monkeypatch, capsys, tmp_path):
    _export_env(monkeypatch, fake_portal, tmp_path)
    cli.main(
        [
            "runs",
            "submit",
            "--tokenizer",
            "jais",
            "--notebook",
            "n.ipynb",
            "--git-revision",
            "abc123",
            "--config",
            '{"learning_rate": 0.0003}',
        ]
    )
    source_id = json.loads(capsys.readouterr().out)["source_id"]
    assert (tmp_path / "runs" / f"{source_id}.json").exists()

    cli.main(
        ["runs", "metric", "--source-id", source_id, "--name", "finewiki_bpb", "--step", "1200", "--value", "1.941"]
    )
    point = fake_portal.requests[-1]["body"]["points"][0]
    assert point["run_source_system"] == "shinning-tokens"
    assert point["run_source_id"] == source_id
    assert point["metric_name"] == "finewiki_bpb"
    assert point["step"] == 1200
    assert point["value"] == 1.941

    cli.main(
        [
            "runs",
            "finish",
            "--source-id",
            source_id,
            "--tokenizer",
            "jais",
            "--notebook",
            "n.ipynb",
            "--gpu-hours",
            "1.2",
        ]
    )
    finished = fake_portal.requests[-1]["body"]["runs"][0]
    assert finished["status"] == "completed"
    assert finished["gpu_hours"] == 1.2
    assert finished["ended_at"].endswith("Z")
    # The finish merges the submitted record; it must not erase these fields.
    assert finished["git_revision"] == "abc123"
    assert finished["config"]["learning_rate"] == 0.0003
    assert finished["started_at"].endswith("Z")


def test_cli_dry_run_makes_no_request(fake_portal, monkeypatch, capsys, tmp_path):
    _export_env(monkeypatch, fake_portal, tmp_path)
    cli.main(["runs", "submit", "--tokenizer", "jais", "--notebook", "n.ipynb", "--dry-run"])
    output = json.loads(capsys.readouterr().out)
    assert output["dry_run"] is True
    assert output["body"]["runs"][0]["status"] == "running"
    assert fake_portal.requests == []


def test_retries_transient_server_error(fake_portal, tmp_path):
    fake_portal.fail_next = 1
    client = portal.PortalClient(config_for(fake_portal, tmp_path))
    body = client.ingest_runs([run_item()])
    assert body["created"] == 1
    posts = [request for request in fake_portal.requests if request["path"] == "/api/v1/ingest/runs"]
    assert len(posts) == 2


def test_missing_token_is_reported(tmp_path):
    client = portal.PortalClient(portal.PortalConfig(base_url="http://127.0.0.1:1", token=""))
    with pytest.raises(portal.PortalError) as error:
        client.ingest_runs([run_item()])
    assert error.value.code == "unauthorized"


def test_offline_queue_then_flush(fake_portal, tmp_path):
    queue_path = tmp_path / "portal-queue.jsonl"
    dead = portal.PortalConfig(
        base_url=f"http://127.0.0.1:{_free_port()}",
        token="test-token",
        timeout=0.2,
        retries=1,
        backoff=0.0,
        queue_path=queue_path,
    )
    with pytest.raises(portal.PortalError) as error:
        portal.PortalClient(dead).ingest_runs([run_item()])
    assert error.value.code == "unreachable"
    assert portal.PortalClient(dead).pending() == 1

    live = portal.PortalClient(config_for(fake_portal, tmp_path))
    assert live.flush() == {"flushed": 1, "failed": 0, "remaining": 0}
    assert not queue_path.exists()
    assert fake_portal.requests[-1]["path"] == "/api/v1/ingest/runs"


def test_find_run_filters_source_system(fake_portal, tmp_path):
    fake_portal.run_rows = [
        {"id": "run_other", "source_system": "other", "source_id": "jais-1"},
        {"id": "run_match", "source_system": "shinning-tokens", "source_id": "jais-1"},
    ]
    run = portal.PortalClient(config_for(fake_portal, tmp_path)).find_run("jais-1")
    assert run is not None and run["id"] == "run_match"


def test_colab_tracker_payloads(tmp_path):
    module = _colab_module()
    tracker = module.ColabTracker("jais", "n.ipynb", token="test-token", queue_path=str(tmp_path / "q.jsonl"))
    tracker.started_at = "2026-12-06T00:00:00Z"

    body = tracker.run_payload("running")
    assert body["source_system"] == "shinning-tokens"
    assert body["config"]["tokenizer"] == "jais"
    point = tracker.metric_payload("loss", 10, 1.5)
    assert point["run_source_system"] == "shinning-tokens"
    assert point["step"] == 10


def test_colab_tracker_lifecycle_against_portal(fake_portal, tmp_path):
    module = _colab_module()
    tracker = module.ColabTracker(
        "jais",
        "n.ipynb",
        base_url=base_url(fake_portal),
        token="test-token",
        retries=1,
        queue_path=str(tmp_path / "q.jsonl"),
    )
    tracker.start()
    assert tracker.run_id == "run_fake_0"
    tracker.metric("loss", 1, 2.0)
    tracker.finish(gpu_hours=1.0)
    paths = [request["path"] for request in fake_portal.requests]
    assert paths == ["/api/v1/ingest/runs", "/api/v1/ingest/metrics", "/api/v1/ingest/runs"]
