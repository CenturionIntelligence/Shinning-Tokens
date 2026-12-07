"""Push Shinning-Tokens training runs into the Centurion portal.

Two transports reach the portal:

* the generic ingestion API (``/api/v1/ingest/runs`` and ``/api/v1/ingest/metrics``)
  with a portal token, used by ``tokenizer-lab runs submit|metric|finish``; and
* the runner API (``/api/v1/runner/heartbeat|metrics|events|complete|fail``)
  with the run-scoped ``tr_`` token a managed Colab launch issues, used by
  ``tokenizer-lab runs runner`` and by the notebook reporter.

Both keep an offline queue so a Colab session that loses the network does not
lose its run record, and both store metadata only. The portal never stores
weights, corpus text or notebook contents.
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

SOURCE_SYSTEM = "shinning-tokens"
DEFAULT_PROJECT = "Shinning-Tokens"
DEFAULT_BASE_URL = "https://centurion-intelligence-internal-portal.fly.dev"
DEFAULT_QUEUE = ".tokenizer-lab/portal-queue.jsonl"
DEFAULT_STATE = ".tokenizer-lab/runs"
RUN_STATUSES = ("queued", "running", "completed", "failed", "killed")
TERMINAL_STATUSES = ("completed", "failed", "killed")
TOKEN_ENV = "CENTURION_PORTAL_TOKEN"
URL_ENV = "CENTURION_PORTAL_URL"
QUEUE_ENV = "CENTURION_PORTAL_QUEUE"
STATE_ENV = "CENTURION_PORTAL_STATE_DIR"

# The managed Colab launch exports these into the runtime; the notebook reporter
# reads the same variables.
RUNNER_PATH = "/api/v1/runner"
RUNNER_TOKEN_ENV = "CENTURION_RUN_TOKEN"
RUNNER_URL_ENV = "CENTURION_RUNNER_URL"
RUNNER_QUEUE_ENV = "CENTURION_RUNNER_QUEUE"
RUNNER_RUN_ID_ENV = "CENTURION_RUN_ID"  # display only; the token identifies the run
DEFAULT_RUNNER_URL = DEFAULT_BASE_URL + RUNNER_PATH
DEFAULT_RUNNER_QUEUE = ".tokenizer-lab/runner-queue.jsonl"
MAX_RESULT_BYTES = 8 * 1024
MAX_EVENT_CHARS = 2_000
MAX_METRIC_NAME = 80
MAX_METRIC_POINTS = 5_000
RUNNER_STATUSES = ("queued", "running")


class PortalError(RuntimeError):
    """A portal request failed; ``status`` and ``code`` mirror the API error."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def utc_now() -> str:
    """RFC 3339 UTC timestamp, the format the portal stores."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_source_id(registry_id: str) -> str:
    """A unique, readable natural key for one training run."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{registry_id}-{stamp}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class PortalConfig:
    """Portal connection settings, read from the environment by default."""

    base_url: str = DEFAULT_BASE_URL
    token: str = ""
    timeout: float = 30.0
    retries: int = 3
    backoff: float = 0.5
    max_batch: int = 5000
    queue_path: Path = Path(DEFAULT_QUEUE)
    state_dir: Path = Path(DEFAULT_STATE)

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> PortalConfig:
        env = os.environ if environ is None else environ
        return cls(
            base_url=env.get(URL_ENV, DEFAULT_BASE_URL).rstrip("/"),
            token=env.get(TOKEN_ENV, ""),
            queue_path=Path(env.get(QUEUE_ENV, DEFAULT_QUEUE)),
            state_dir=Path(env.get(STATE_ENV, DEFAULT_STATE)),
        )


def _require_text(item: dict[str, Any], fields: Iterable[str], index: int) -> None:
    missing = [name for name in fields if item.get(name) in (None, "")]
    if missing:
        raise ValueError(f"item {index} is missing {', '.join(missing)}")


def _check_run(item: dict[str, Any], index: int) -> None:
    _require_text(item, ("source_system", "source_id", "name", "status"), index)
    if item["status"] not in RUN_STATUSES:
        raise ValueError(f"item {index} status must be one of {', '.join(RUN_STATUSES)}")


def _check_metric(item: dict[str, Any], index: int) -> None:
    _require_text(item, ("metric_name", "ts"), index)
    if not isinstance(item.get("step"), int) or item["step"] < 0:
        raise ValueError(f"item {index} step must be a non-negative integer")
    if not isinstance(item.get("value"), (int, float)):
        raise ValueError(f"item {index} value must be a number")
    if item.get("run_id"):
        return
    if not (item.get("run_source_system") and item.get("run_source_id")):
        raise ValueError(f"item {index} needs run_id or run_source_system plus run_source_id")


class PortalClient:
    """Small, synchronous client for the Centurion portal run API."""

    def __init__(self, config: PortalConfig | None = None, *, session: requests.Session | None = None) -> None:
        self.config = config or PortalConfig.from_env()
        self.session = session or requests.Session()

    # -- transport ------------------------------------------------------
    def _headers(self, idempotency_key: str | None = None) -> dict[str, str]:
        if not self.config.token:
            raise PortalError(f"{TOKEN_ENV} is not set", code="unauthorized")
        headers = {"Authorization": f"Bearer {self.config.token}", "Accept": "application/json"}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key[:200]
        return headers

    @staticmethod
    def _json(response: requests.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError:
            return {}
        return body if isinstance(body, dict) else {"value": body}

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        dry_run: bool = False,
        enqueue: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.config.base_url}{path}"
        if dry_run:
            return {"dry_run": True, "method": method, "url": url, "params": params, "body": payload}
        headers = self._headers(idempotency_key or uuid.uuid4().hex)
        if payload is not None:
            headers["Content-Type"] = "application/json"
        attempts = max(1, self.config.retries)
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = self.session.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=payload,
                    timeout=self.config.timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(self.config.backoff * (2**attempt))
                    continue
                if enqueue and payload is not None:
                    self.enqueue(path, payload)
                raise PortalError(f"portal unreachable: {exc}", code="unreachable") from exc
            if response.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                time.sleep(self.config.backoff * (2**attempt))
                continue
            body = self._json(response)
            if response.status_code >= 400:
                error = body.get("error") if isinstance(body, dict) else None
                error = error if isinstance(error, dict) else {}
                raise PortalError(
                    error.get("message") or f"portal returned HTTP {response.status_code}",
                    status=response.status_code,
                    code=error.get("code"),
                )
            return body
        raise PortalError(f"portal unreachable: {last_error}", code="unreachable") from last_error

    def _post(self, path: str, key: str, items: list[dict[str, Any]], *, dry_run: bool = False) -> dict[str, Any]:
        if not items:
            return {"results": [], "created": 0, "updated": 0, "unchanged": 0, "errors": 0}
        if dry_run:
            return self._request("POST", path, payload={key: items}, dry_run=True)
        size = max(1, self.config.max_batch)
        responses = [
            self._request("POST", path, payload={key: items[start : start + size]}, enqueue=True)
            for start in range(0, len(items), size)
        ]
        if len(responses) == 1:
            return responses[0]
        merged: dict[str, Any] = {"batches": len(responses), "results": []}
        for field in ("created", "updated", "unchanged", "errors"):
            merged[field] = sum(int(response.get(field, 0)) for response in responses)
        for response in responses:
            merged["results"].extend(response.get("results", []))
        return merged

    # -- ingestion ------------------------------------------------------
    def ingest_runs(self, runs: Iterable[dict[str, Any]], *, dry_run: bool = False) -> dict[str, Any]:
        items = [dict(run) for run in runs]
        for index, item in enumerate(items):
            _check_run(item, index)
        return self._post("/api/v1/ingest/runs", "runs", items, dry_run=dry_run)

    def ingest_metrics(self, points: Iterable[dict[str, Any]], *, dry_run: bool = False) -> dict[str, Any]:
        items = [dict(point) for point in points]
        for index, item in enumerate(items):
            _check_metric(item, index)
        return self._post("/api/v1/ingest/metrics", "points", items, dry_run=dry_run)

    def ingest_shining_release(self, release: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
        return self._post("/api/v1/ingest/shining-releases", "releases", [dict(release)], dry_run=dry_run)

    # -- read API -------------------------------------------------------
    def list_runs(self, *, q: str = "", status: str = "", limit: int = 100, offset: int = 0) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if q:
            params["q"] = q
        if status:
            params["status"] = status
        return self._request("GET", "/api/v1/runs", params=params)

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/runs/{run_id}")

    def find_run(self, source_id: str, *, status: str = "", limit: int = 500) -> dict[str, Any] | None:
        body = self.list_runs(status=status, limit=limit)
        for run in body.get("runs", []):
            if run.get("source_system") == SOURCE_SYSTEM and run.get("source_id") == source_id:
                return run
        return None

    # -- offline queue --------------------------------------------------
    def enqueue(self, path: str, payload: dict[str, Any]) -> None:
        self.config.queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"path": path, "body": payload, "queued_at": utc_now()}
        with self.config.queue_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def pending(self) -> int:
        path = self.config.queue_path
        if not path.exists():
            return 0
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

    def flush(self) -> dict[str, int]:
        """Replay queued writes; drop entries the portal permanently rejects."""
        path = self.config.queue_path
        if not path.exists():
            return {"flushed": 0, "failed": 0, "remaining": 0}
        entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        remaining: list[dict[str, Any]] = []
        flushed = failed = 0
        for entry in entries:
            try:
                self._request("POST", entry["path"], payload=entry["body"], enqueue=False)
                flushed += 1
            except PortalError as exc:
                failed += 1
                if exc.code == "unreachable":
                    remaining.append(entry)
        if remaining:
            path.write_text(
                "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in remaining), encoding="utf-8"
            )
        else:
            path.unlink(missing_ok=True)
        return {"flushed": flushed, "failed": failed, "remaining": len(remaining)}


@dataclass(frozen=True)
class RunnerConfig:
    """Runner API settings, read from the managed-launch environment by default."""

    runner_url: str = DEFAULT_RUNNER_URL
    token: str = ""
    timeout: float = 30.0
    retries: int = 3
    backoff: float = 0.5
    queue_path: Path = Path(DEFAULT_RUNNER_QUEUE)

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> RunnerConfig:
        env = os.environ if environ is None else environ
        runner_url = env.get(RUNNER_URL_ENV, "").strip()
        if not runner_url:
            runner_url = env.get(URL_ENV, DEFAULT_BASE_URL)
        runner_url = runner_url.rstrip("/")
        if not runner_url.endswith(RUNNER_PATH):
            runner_url += RUNNER_PATH
        return cls(
            runner_url=runner_url,
            token=env.get(RUNNER_TOKEN_ENV, "").strip(),
            queue_path=Path(env.get(RUNNER_QUEUE_ENV, DEFAULT_RUNNER_QUEUE)),
        )


def is_run_finished(error: PortalError) -> bool:
    """Whether the portal refused a runner report because the run has ended."""
    return error.status == 409


def _runner_text(field: str, value: str, limit: int) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"'{field}' must not be empty")
    if len(text) > limit:
        raise ValueError(f"'{field}' must be at most {limit} characters")
    return text


def metric_point(item: dict[str, Any]) -> dict[str, Any]:
    """Validate one runner metric sample and return the payload shape."""
    name = _runner_text("metric_name", str(item.get("metric_name", "")), MAX_METRIC_NAME)
    step = item.get("step", 0)
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("'step' must be a non-negative integer")
    value = item.get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError("'value' must be a finite number")
    point = {"metric_name": name, "step": step, "ts": str(item.get("ts") or utc_now()), "value": float(value)}
    return point


def result_object(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate the closing summary: a small JSON object, never a dump of outputs."""
    if result is None:
        return None
    if not isinstance(result, dict):
        raise ValueError("'result' must be a JSON object")
    size = len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    if size > MAX_RESULT_BYTES:
        raise ValueError(
            f"'result' must be at most {MAX_RESULT_BYTES} bytes of JSON; a run records metadata, not outputs"
        )
    return result


class RunnerClient:
    """Client for the run-scoped runner API (``/api/v1/runner``).

    The ``tr_`` token identifies exactly one run, so no call names a run id. A
    ``409`` means the run has finished (completed, failed, or was cancelled) and
    names the final status in the error message; nothing retries.
    """

    def __init__(self, config: RunnerConfig | None = None, *, session: requests.Session | None = None) -> None:
        self.config = config or RunnerConfig.from_env()
        self.session = session or requests.Session()

    # -- transport ------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        if not self.config.token:
            raise PortalError(f"{RUNNER_TOKEN_ENV} is not set", code="unauthorized")
        return {"Authorization": f"Bearer {self.config.token}", "Accept": "application/json"}

    @staticmethod
    def _json(response: requests.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError:
            return {}
        return body if isinstance(body, dict) else {"value": body}

    def _request(self, path: str, payload: dict[str, Any], *, dry_run: bool = False, enqueue: bool = True) -> dict:
        url = f"{self.config.runner_url}{path}"
        if dry_run:
            return {"dry_run": True, "method": "POST", "url": url, "body": payload}
        headers = self._headers()
        headers["Content-Type"] = "application/json"
        attempts = max(1, self.config.retries)
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = self.session.post(url, headers=headers, json=payload, timeout=self.config.timeout)
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(self.config.backoff * (2**attempt))
                    continue
                if enqueue:
                    self.enqueue(path, payload)
                raise PortalError(f"portal unreachable: {exc}", code="unreachable") from exc
            if response.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                time.sleep(self.config.backoff * (2**attempt))
                continue
            body = self._json(response)
            if response.status_code >= 400:
                error = body.get("error") if isinstance(body, dict) else None
                error = error if isinstance(error, dict) else {}
                raise PortalError(
                    error.get("message") or f"portal returned HTTP {response.status_code}",
                    status=response.status_code,
                    code=error.get("code"),
                )
            return body
        raise PortalError(f"portal unreachable: {last_error}", code="unreachable") from last_error

    # -- runner calls ---------------------------------------------------
    def heartbeat(
        self,
        *,
        status: str | None = None,
        message: str | None = None,
        colab_runtime_id: str | None = None,
        colab_session_id: str | None = None,
        colab_execution_id: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Post a heartbeat, optionally moving a queued run to running."""
        body: dict[str, Any] = {}
        if status is not None:
            if status not in RUNNER_STATUSES:
                raise ValueError(f"status must be one of {', '.join(RUNNER_STATUSES)}")
            body["status"] = status
        for field, value in (
            ("message", message),
            ("colab_runtime_id", colab_runtime_id),
            ("colab_session_id", colab_session_id),
            ("colab_execution_id", colab_execution_id),
        ):
            if value:
                body[field] = _runner_text(field, value, MAX_EVENT_CHARS if field == "message" else 200)
        return self._request("/heartbeat", body, dry_run=dry_run)

    def metrics(self, points: Iterable[dict[str, Any]], *, dry_run: bool = False) -> dict[str, Any]:
        """Report a batch of metric samples."""
        items = [metric_point(item) for item in points]
        if not items:
            return {"ok": True, "accepted": 0}
        if len(items) > MAX_METRIC_POINTS:
            raise ValueError(f"a metric report may hold at most {MAX_METRIC_POINTS} points")
        return self._request("/metrics", {"points": items}, dry_run=dry_run)

    def metric(
        self, metric_name: str, step: int, value: float, *, ts: str | None = None, dry_run: bool = False
    ) -> dict[str, Any]:
        """Report one metric sample."""
        return self.metrics([{"metric_name": metric_name, "step": step, "value": value, "ts": ts}], dry_run=dry_run)

    def event(self, kind: str, message: str = "", *, dry_run: bool = False) -> dict[str, Any]:
        """Append a short lifecycle event."""
        body = {"kind": _runner_text("kind", kind, 40), "message": message.strip()[:MAX_EVENT_CHARS]}
        return self._request("/events", body, dry_run=dry_run)

    def complete(self, result: dict[str, Any] | None = None, *, dry_run: bool = False) -> dict[str, Any]:
        """Finish the run as completed with a small closing summary."""
        body: dict[str, Any] = {}
        if result_object(result) is not None:
            body["result"] = result
        return self._request("/complete", body, dry_run=dry_run)

    def fail(self, error: str, result: dict[str, Any] | None = None, *, dry_run: bool = False) -> dict[str, Any]:
        """Finish the run as failed."""
        body: dict[str, Any] = {"error": _runner_text("error", error, MAX_EVENT_CHARS)}
        if result_object(result) is not None:
            body["result"] = result
        return self._request("/fail", body, dry_run=dry_run)

    # -- offline queue --------------------------------------------------
    def enqueue(self, path: str, payload: dict[str, Any]) -> None:
        """Store a report the portal could not take yet."""
        self.config.queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"path": path, "body": payload, "queued_at": utc_now()}
        with self.config.queue_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def pending(self) -> int:
        path = self.config.queue_path
        if not path.exists():
            return 0
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

    def flush(self) -> dict[str, int]:
        """Replay queued reports; drop those the portal permanently rejects."""
        path = self.config.queue_path
        if not path.exists():
            return {"flushed": 0, "failed": 0, "remaining": 0}
        entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        remaining: list[dict[str, Any]] = []
        flushed = failed = 0
        for entry in entries:
            try:
                self._request(entry["path"], entry["body"], enqueue=False)
                flushed += 1
            except PortalError as exc:
                failed += 1
                if exc.code == "unreachable":
                    remaining.append(entry)
        if remaining:
            path.write_text(
                "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in remaining), encoding="utf-8"
            )
        else:
            path.unlink(missing_ok=True)
        return {"flushed": flushed, "failed": failed, "remaining": len(remaining)}


def _first_id(body: dict[str, Any]) -> str | None:
    results = body.get("results") or []
    if not results:
        return None
    first = results[0]
    if first.get("status") == "error":
        raise PortalError(first.get("error") or "the portal rejected the run", code="bad_request")
    return first.get("id")


class RunTracker:
    """One training run's lifecycle: start, metrics, finish."""

    def __init__(
        self,
        client: PortalClient,
        *,
        registry_id: str,
        notebook: str,
        name: str | None = None,
        source_id: str | None = None,
        project: str = DEFAULT_PROJECT,
        model_family: str = "gemma3-270m",
        git_revision: str = "",
        owner: str = "",
        config: dict[str, Any] | None = None,
        started_at: str | None = None,
    ) -> None:
        if not registry_id or not notebook:
            raise ValueError("registry_id and notebook are required")
        self.client = client
        self.registry_id = registry_id
        self.notebook = notebook
        self.name = name or f"gemma-270m-{registry_id}-pilot"
        self.source_id = source_id or new_source_id(registry_id)
        self.project = project
        self.model_family = model_family
        self.git_revision = git_revision
        self.owner = owner
        self.config = dict(config or {})
        self.started_at = started_at
        self.run_id: str | None = None
        self.status = "queued"

    def payload(self, status: str, *, ended_at: str | None = None, gpu_hours: float | None = None) -> dict[str, Any]:
        if status not in RUN_STATUSES:
            raise ValueError(f"status must be one of {', '.join(RUN_STATUSES)}")
        body: dict[str, Any] = {
            "source_system": SOURCE_SYSTEM,
            "source_id": self.source_id,
            "name": self.name,
            "project": self.project,
            "model_family": self.model_family,
            "git_revision": self.git_revision,
            "status": status,
            "config": {**self.config, "tokenizer": self.registry_id, "notebook": self.notebook},
        }
        if self.owner:
            body["owner"] = self.owner
        if self.started_at:
            body["started_at"] = self.started_at
        if ended_at:
            body["ended_at"] = ended_at
        if gpu_hours is not None:
            body["gpu_hours"] = float(gpu_hours)
        return body

    # The portal run upsert replaces every optional column, so a finish that
    # only sent name+status would erase config, started_at and git_revision.
    # Keep the submitted payload beside the run and merge it on later updates.
    def _state_path(self) -> Path:
        return self.client.config.state_dir / f"{self.source_id}.json"

    def _write_state(self, payload: dict[str, Any]) -> None:
        path = self._state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"run_id": self.run_id, "payload": payload}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _read_state(self) -> dict[str, Any] | None:
        path = self._state_path()
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def start(self) -> dict[str, Any]:
        if self.started_at is None:
            self.started_at = utc_now()
        payload = self.payload("running")
        body = self.client.ingest_runs([payload])
        self.status = "running"
        self.run_id = _first_id(body)
        self._write_state(payload)
        return body

    def metric(self, metric_name: str, step: int, value: float, *, ts: str | None = None) -> dict[str, Any]:
        if not self.run_id:
            raise RuntimeError("start the run before sending metrics")
        point = {
            "run_source_system": SOURCE_SYSTEM,
            "run_source_id": self.source_id,
            "metric_name": metric_name,
            "step": int(step),
            "ts": ts or utc_now(),
            "value": float(value),
        }
        return self.client.ingest_metrics([point])

    def finish_payload(
        self,
        status: str = "completed",
        *,
        gpu_hours: float | None = None,
        ended_at: str | None = None,
    ) -> dict[str, Any]:
        if status not in TERMINAL_STATUSES:
            raise ValueError(f"finish status must be one of {', '.join(TERMINAL_STATUSES)}")
        stored = self._read_state()
        if stored:
            payload = dict(stored["payload"])
            payload["status"] = status
            payload["ended_at"] = ended_at or utc_now()
            if gpu_hours is not None:
                payload["gpu_hours"] = float(gpu_hours)
            self.run_id = self.run_id or stored.get("run_id")
            return payload
        return self.payload(status, ended_at=ended_at or utc_now(), gpu_hours=gpu_hours)

    def finish(
        self,
        status: str = "completed",
        *,
        gpu_hours: float | None = None,
        ended_at: str | None = None,
    ) -> dict[str, Any]:
        payload = self.finish_payload(status, gpu_hours=gpu_hours, ended_at=ended_at)
        body = self.client.ingest_runs([payload])
        self.status = status
        self._write_state(payload)
        return body
