"""Track a Gemma-270M Colab training pilot in the Centurion portal.

Standalone (standard library only) so a notebook can upload or paste this file
without installing the repository. Two transports exist:

* :class:`ColabTracker` posts to the generic ingestion API with a portal token
  (``CENTURION_PORTAL_TOKEN``);
* :class:`RunnerTracker` posts to the run-scoped runner API with the ``tr_``
  token a managed Colab launch issues (``CENTURION_RUN_TOKEN``), plus
  :func:`instrument_notebook`, which gives a generated notebook a self-contained
  reporter cell that uses that token.

Nothing here stores weights, corpus text or notebook contents.

Typical notebook use::

    from portal_tracking import ColabTracker

    tracker = ColabTracker("jais", "gemma_270m_colab_v5e1_V4_10_1__jais.ipynb")
    tracker.start()
    tracker.metric("finewiki_bpb", step=1200, value=1.941)
    tracker.finish(gpu_hours=1.23)

Set ``CENTURION_PORTAL_TOKEN`` (and optionally ``CENTURION_PORTAL_URL``) in the
Colab secrets panel; the tracker reads it from the environment first and from
``google.colab.userdata`` second. A managed launch instead exports
``CENTURION_RUN_TOKEN``, ``CENTURION_RUNNER_URL`` and ``CENTURION_RUN_ID``.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SOURCE_SYSTEM = "shinning-tokens"
DEFAULT_PROJECT = "Shinning-Tokens"
DEFAULT_BASE_URL = "https://centurion-intelligence-internal-portal.fly.dev"
DEFAULT_QUEUE = ".tokenizer-lab/portal-queue.jsonl"
RUN_STATUSES = ("queued", "running", "completed", "failed", "killed")
TERMINAL_STATUSES = ("completed", "failed", "killed")
TOKEN_ENV = "CENTURION_PORTAL_TOKEN"
URL_ENV = "CENTURION_PORTAL_URL"
QUEUE_ENV = "CENTURION_PORTAL_QUEUE"

RUNNER_PATH = "/api/v1/runner"
RUNNER_TOKEN_ENV = "CENTURION_RUN_TOKEN"
RUNNER_URL_ENV = "CENTURION_RUNNER_URL"
RUNNER_QUEUE_ENV = "CENTURION_RUNNER_QUEUE"
RUNNER_RUN_ID_ENV = "CENTURION_RUN_ID"
DEFAULT_RUNNER_QUEUE = ".tokenizer-lab/runner-queue.jsonl"
RUNNER_STATUSES = ("queued", "running")
MAX_RESULT_BYTES = 8 * 1024


class PortalError(RuntimeError):
    """A portal request failed; ``status`` and ``code`` mirror the API error."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_source_id(registry_id: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{registry_id}-{stamp}-{uuid.uuid4().hex[:8]}"


def _token_from_colab() -> str:
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        return userdata.get(TOKEN_ENV) or ""
    except Exception:
        return ""


class ColabTracker:
    """One notebook run: start, metric points, finish, with an offline queue."""

    def __init__(
        self,
        registry_id: str,
        notebook: str,
        *,
        name: str | None = None,
        source_id: str | None = None,
        project: str = DEFAULT_PROJECT,
        model_family: str = "gemma3-270m",
        git_revision: str = "",
        owner: str = "",
        config: dict[str, Any] | None = None,
        base_url: str | None = None,
        token: str | None = None,
        queue_path: str | None = None,
        timeout: float = 30.0,
        retries: int = 3,
    ) -> None:
        if not registry_id or not notebook:
            raise ValueError("registry_id and notebook are required")
        self.registry_id = registry_id
        self.notebook = notebook
        self.name = name or f"gemma-270m-{registry_id}-pilot"
        self.source_id = source_id or new_source_id(registry_id)
        self.project = project
        self.model_family = model_family
        self.git_revision = git_revision
        self.owner = owner
        self.config = dict(config or {})
        self.base_url = (base_url or os.environ.get(URL_ENV, DEFAULT_BASE_URL)).rstrip("/")
        self.token = token or os.environ.get(TOKEN_ENV, "") or _token_from_colab()
        self.queue_path = Path(queue_path or os.environ.get(QUEUE_ENV, DEFAULT_QUEUE))
        self.timeout = timeout
        self.retries = retries
        self.started_at: str | None = None
        self.run_id: str | None = None
        self.status = "queued"

    # -- payloads -------------------------------------------------------
    def run_payload(
        self, status: str, *, ended_at: str | None = None, gpu_hours: float | None = None
    ) -> dict[str, Any]:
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

    def metric_payload(self, metric_name: str, step: int, value: float, *, ts: str | None = None) -> dict[str, Any]:
        return {
            "run_source_system": SOURCE_SYSTEM,
            "run_source_id": self.source_id,
            "metric_name": metric_name,
            "step": int(step),
            "ts": ts or utc_now(),
            "value": float(value),
        }

    # -- transport ------------------------------------------------------
    def _post(self, path: str, body: dict[str, Any], *, enqueue: bool = True) -> dict[str, Any]:
        if not self.token:
            raise PortalError(f"{TOKEN_ENV} is not set", code="unauthorized")
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=raw,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Idempotency-Key": uuid.uuid4().hex,
            },
        )
        last: Exception | None = None
        for attempt in range(max(1, self.retries)):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read() or b"{}")
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                try:
                    error = json.loads(exc.read() or b"{}").get("error") or {}
                except ValueError:
                    error = {}
                raise PortalError(
                    error.get("message") or f"portal returned HTTP {exc.code}",
                    status=exc.code,
                    code=error.get("code"),
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
                if attempt + 1 < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                if enqueue:
                    self._enqueue(path, body)
                raise PortalError(f"portal unreachable: {exc}", code="unreachable") from exc
        raise PortalError(f"portal unreachable: {last}", code="unreachable") from last

    def _enqueue(self, path: str, body: dict[str, Any]) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        with self.queue_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"path": path, "body": body, "queued_at": utc_now()}, ensure_ascii=False) + "\n")

    def flush(self) -> dict[str, int]:
        """Replay queued writes; drop entries the portal permanently rejects."""
        if not self.queue_path.exists():
            return {"flushed": 0, "failed": 0, "remaining": 0}
        entries = [
            json.loads(line) for line in self.queue_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        remaining: list[dict[str, Any]] = []
        flushed = failed = 0
        for entry in entries:
            try:
                self._post(entry["path"], entry["body"], enqueue=False)
                flushed += 1
            except PortalError as exc:
                failed += 1
                if exc.code == "unreachable":
                    remaining.append(entry)
        if remaining:
            self.queue_path.write_text(
                "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in remaining), encoding="utf-8"
            )
        else:
            self.queue_path.unlink(missing_ok=True)
        return {"flushed": flushed, "failed": failed, "remaining": len(remaining)}

    # -- lifecycle ------------------------------------------------------
    def start(self) -> dict[str, Any]:
        self.started_at = utc_now()
        body = self._post("/api/v1/ingest/runs", {"runs": [self.run_payload("running")]})
        results = body.get("results") or []
        if results and results[0].get("status") == "error":
            raise PortalError(results[0].get("error") or "the portal rejected the run", code="bad_request")
        self.run_id = (results[0].get("id") if results else None) or None
        self.status = "running"
        return body

    def metric(self, metric_name: str, step: int, value: float, *, ts: str | None = None) -> dict[str, Any]:
        if not self.run_id:
            raise RuntimeError("start the run before sending metrics")
        return self._post("/api/v1/ingest/metrics", {"points": [self.metric_payload(metric_name, step, value, ts=ts)]})

    def finish(self, status: str = "completed", *, gpu_hours: float | None = None) -> dict[str, Any]:
        if status not in TERMINAL_STATUSES:
            raise ValueError(f"finish status must be one of {', '.join(TERMINAL_STATUSES)}")
        body = self._post(
            "/api/v1/ingest/runs",
            {"runs": [self.run_payload(status, ended_at=utc_now(), gpu_hours=gpu_hours)]},
        )
        self.status = status
        return body


# ---------------------------------------------------------------------------
# Runner API (managed Colab launch)
# ---------------------------------------------------------------------------


def _runner_token_from_colab() -> str:
    """Read the run token from the Colab secrets panel when it is not exported."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        return userdata.get(RUNNER_TOKEN_ENV) or ""
    except Exception:
        return ""


def _runner_metric_point(item: dict[str, Any]) -> dict[str, Any]:
    name = str(item.get("metric_name", "")).strip()
    if not name or len(name) > 80:
        raise ValueError("metric_name must contain 1-80 characters")
    step = item.get("step", 0)
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("step must be a non-negative integer")
    value = item.get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError("value must be a finite number")
    return {"metric_name": name, "step": step, "ts": str(item.get("ts") or utc_now()), "value": float(value)}


def _runner_result(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if result is None:
        return None
    if not isinstance(result, dict):
        raise ValueError("result must be a JSON object")
    if len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > MAX_RESULT_BYTES:
        raise ValueError(f"result must be at most {MAX_RESULT_BYTES} bytes; a run records metadata, not outputs")
    return result


class RunnerTracker:
    """Report one managed run through the run-scoped runner API.

    The ``tr_`` token identifies the run, so no call names a run id. A ``409``
    means the run has ended (completed, failed, or cancelled) and is raised as
    :class:`PortalError` with ``status=409``; nothing retries.
    """

    def __init__(
        self,
        token: str | None = None,
        runner_url: str | None = None,
        *,
        queue_path: str | None = None,
        timeout: float = 30.0,
        retries: int = 3,
    ) -> None:
        self.token = (token or os.environ.get(RUNNER_TOKEN_ENV, "") or _runner_token_from_colab()).strip()
        url = (runner_url or os.environ.get(RUNNER_URL_ENV, "")).strip().rstrip("/")
        if not url:
            url = os.environ.get(URL_ENV, DEFAULT_BASE_URL).rstrip("/") + RUNNER_PATH
        self.runner_url = url if url.endswith(RUNNER_PATH) else url + RUNNER_PATH
        self.run_id = os.environ.get(RUNNER_RUN_ID_ENV, "").strip()
        self.queue_path = Path(queue_path or os.environ.get(RUNNER_QUEUE_ENV, DEFAULT_RUNNER_QUEUE))
        self.timeout = timeout
        self.retries = max(1, retries)

    # -- transport ------------------------------------------------------
    def _post(
        self, path: str, body: dict[str, Any], *, dry_run: bool = False, enqueue: bool = True
    ) -> dict[str, Any]:
        if dry_run:
            return {"dry_run": True, "method": "POST", "url": self.runner_url + path, "body": body}
        if not self.token:
            raise PortalError(f"{RUNNER_TOKEN_ENV} is not set", code="unauthorized")
        request = urllib.request.Request(
            self.runner_url + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read() or b"{}")
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                try:
                    error = json.loads(exc.read() or b"{}").get("error") or {}
                except ValueError:
                    error = {}
                raise PortalError(
                    error.get("message") or f"portal returned HTTP {exc.code}",
                    status=exc.code,
                    code=error.get("code"),
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
                if attempt + 1 < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                if enqueue:
                    self._enqueue(path, body)
                raise PortalError(f"portal unreachable: {exc}", code="unreachable") from exc
        raise PortalError(f"portal unreachable: {last}", code="unreachable") from last

    def _enqueue(self, path: str, body: dict[str, Any]) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"path": path, "body": body, "queued_at": utc_now()}
        with self.queue_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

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
                body[field] = value[:2000].strip()
        return self._post("/heartbeat", body, dry_run=dry_run)

    def metrics(self, points: list[dict[str, Any]], *, dry_run: bool = False) -> dict[str, Any]:
        items = [_runner_metric_point(item) for item in points]
        if not items:
            return {"ok": True, "accepted": 0}
        if len(items) > 5000:
            raise ValueError("a metric report may hold at most 5000 points")
        return self._post("/metrics", {"points": items}, dry_run=dry_run)

    def metric(
        self, metric_name: str, step: int, value: float, *, ts: str | None = None, dry_run: bool = False
    ) -> dict[str, Any]:
        return self.metrics([{"metric_name": metric_name, "step": step, "value": value, "ts": ts}], dry_run=dry_run)

    def event(self, kind: str, message: str = "", *, dry_run: bool = False) -> dict[str, Any]:
        body = {"kind": str(kind).strip()[:40], "message": message[:2000]}
        return self._post("/events", body, dry_run=dry_run)

    def complete(self, result: dict[str, Any] | None = None, *, dry_run: bool = False) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if _runner_result(result) is not None:
            body["result"] = result
        return self._post("/complete", body, dry_run=dry_run)

    def fail(self, error: str, result: dict[str, Any] | None = None, *, dry_run: bool = False) -> dict[str, Any]:
        text = str(error).strip()
        if not text:
            raise ValueError("error must not be empty")
        body: dict[str, Any] = {"error": text[:2000]}
        if _runner_result(result) is not None:
            body["result"] = result
        return self._post("/fail", body, dry_run=dry_run)

    # -- offline queue --------------------------------------------------
    def pending(self) -> int:
        if not self.queue_path.exists():
            return 0
        return sum(1 for line in self.queue_path.read_text(encoding="utf-8").splitlines() if line.strip())

    def flush(self) -> dict[str, int]:
        if not self.queue_path.exists():
            return {"flushed": 0, "failed": 0, "remaining": 0}
        entries = [
            json.loads(line) for line in self.queue_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        remaining: list[dict[str, Any]] = []
        flushed = failed = 0
        for entry in entries:
            try:
                self._post(entry["path"], entry["body"], enqueue=False)
                flushed += 1
            except PortalError as exc:
                failed += 1
                if exc.code == "unreachable":
                    remaining.append(entry)
        if remaining:
            self.queue_path.write_text(
                "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in remaining), encoding="utf-8"
            )
        else:
            self.queue_path.unlink(missing_ok=True)
        return {"flushed": flushed, "failed": failed, "remaining": len(remaining)}


# ---------------------------------------------------------------------------
# Notebook instrumentation
# ---------------------------------------------------------------------------

# The reporter cell is self-contained: the suite's contract is that a notebook
# is uploaded alone, so it cannot import this module.
NOTEBOOK_REPORTER_CELL = '''# --- Centurion portal reporter (managed launch) -----------------------------
# A managed Colab launch exports CENTURION_RUN_TOKEN, CENTURION_RUNNER_URL and
# CENTURION_RUN_ID. With that token this cell reports heartbeats, metrics and
# the closing summary through the runner API; without it every function is a
# no-op and the notebook behaves exactly as before.
import json as _centurion_json
import os as _centurion_os
import threading as _centurion_threading
import time as _centurion_time
import urllib.error as _centurion_http_error
import urllib.request as _centurion_http

_CENTURION_TOKEN = _centurion_os.environ.get("CENTURION_RUN_TOKEN", "").strip()
_CENTURION_URL = _centurion_os.environ.get("CENTURION_RUNNER_URL", "").strip().rstrip("/")
_CENTURION_RUN_ID = _centurion_os.environ.get("CENTURION_RUN_ID", "").strip()
_CENTURION_QUEUE = _centurion_os.environ.get("CENTURION_RUNNER_QUEUE", ".tokenizer-lab/runner-queue.jsonl")
_CENTURION_STOP = _centurion_threading.Event()
_CENTURION_THREAD = None
_CENTURION_FINISHED = False
_CENTURION_LOCK = _centurion_threading.Lock()


class CenturionRunFinished(RuntimeError):
    """The portal reports that the run has already ended."""


def _centurion_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _centurion_enqueue(path, body):
    try:
        _centurion_os.makedirs(_centurion_os.path.dirname(_CENTURION_QUEUE) or ".", exist_ok=True)
        with _CENTURION_LOCK:
            with open(_CENTURION_QUEUE, "a", encoding="utf-8") as handle:
                handle.write(_centurion_json.dumps({"path": path, "body": body, "queued_at": _centurion_now()}) + "\\n")
    except Exception:
        pass


def _centurion_post(path, body, enqueue=True):
    if not _CENTURION_TOKEN:
        return {"ok": False, "skipped": "CENTURION_RUN_TOKEN is not set"}
    request = _centurion_http.Request(
        _CENTURION_URL + path,
        data=_centurion_json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Authorization": "Bearer " + _CENTURION_TOKEN, "Content-Type": "application/json"},
    )
    last = None
    for attempt in range(3):
        try:
            with _centurion_http.urlopen(request, timeout=30) as response:
                return _centurion_json.loads(response.read() or b"{}")
        except _centurion_http_error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                _centurion_time.sleep(0.5 * (2 ** attempt))
                continue
            if exc.code == 409:
                raise CenturionRunFinished("the portal reports this run has already finished")
            raise RuntimeError("portal returned HTTP %d" % exc.code)
        except (_centurion_http_error.URLError, TimeoutError) as exc:
            last = exc
            if attempt < 2:
                _centurion_time.sleep(0.5 * (2 ** attempt))
                continue
            if enqueue:
                _centurion_enqueue(path, body)
            raise RuntimeError("portal unreachable: %s" % exc)
    raise RuntimeError("portal unreachable: %s" % last)


def centurion_flush():
    """Replay reports queued while the portal was unreachable."""
    path = _centurion_os.path.expanduser(_CENTURION_QUEUE)
    if not _centurion_os.path.exists(path):
        return {"flushed": 0, "failed": 0, "remaining": 0}
    with open(path, encoding="utf-8") as handle:
        entries = [_centurion_json.loads(line) for line in handle if line.strip()]
    remaining, flushed, failed = [], 0, 0
    for entry in entries:
        try:
            _centurion_post(entry["path"], entry["body"], enqueue=False)
            flushed += 1
        except CenturionRunFinished:
            failed += 1
        except Exception:
            failed += 1
            remaining.append(entry)
    if remaining:
        with _CENTURION_LOCK:
            with open(path, "w", encoding="utf-8") as handle:
                for entry in remaining:
                    handle.write(_centurion_json.dumps(entry) + "\\n")
    else:
        try:
            _centurion_os.remove(path)
        except OSError:
            pass
    return {"flushed": flushed, "failed": failed, "remaining": len(remaining)}


def _centurion_heartbeat_loop():
    while not _CENTURION_STOP.wait(120):
        if _CENTURION_FINISHED:
            return
        try:
            centurion_flush()
        except Exception:
            pass
        try:
            _centurion_post("/heartbeat", {"status": "running", "message": "notebook heartbeat"})
        except Exception:
            continue


def centurion_stop():
    _CENTURION_STOP.set()


def centurion_metric(metric_name, step, value, ts=None):
    point = {"metric_name": str(metric_name), "step": int(step), "ts": ts or _centurion_now(), "value": float(value)}
    return _centurion_post("/metrics", {"points": [point]})


def centurion_event(kind, message=""):
    return _centurion_post("/events", {"kind": str(kind)[:40], "message": str(message)[:2000]})


def _centurion_section(value):
    return value if isinstance(value, dict) else {}


def _centurion_metrics(result):
    points = []

    def add(name, step, value):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value == value and abs(value) != float("inf"):
                points.append({"metric_name": name, "step": int(step), "ts": _centurion_now(), "value": float(value)})

    for label, step in (("initial_eval", 0), ("final_eval", 1)):
        section = _centurion_section(_centurion_section(result).get(label))
        wiki = _centurion_section(section.get("wiki"))
        in_mix = _centurion_section(section.get("in_mix"))
        add("finewiki_bpb", step, wiki.get("language_macro_bpb"))
        add("mean_text_token_loss", step, wiki.get("mean_text_token_loss"))
        add("in_mix_bpb", step, in_mix.get("pooled_bpb"))
    for name in ("tokens_per_second", "training_seconds", "scored_tokens", "updates"):
        add(name, 0, _centurion_section(result).get(name))
    return points[:5000]


def _centurion_summary(result):
    if not isinstance(result, dict):
        return None
    context = globals().get("CONFIG")
    context = context if isinstance(context, dict) else {}
    initial = _centurion_section(_centurion_section(result.get("initial_eval")).get("wiki"))
    final = _centurion_section(_centurion_section(result.get("final_eval")).get("wiki"))
    summary = {
        "version": result.get("version"),
        "tokenizer": context.get("tokenizer_registry_id"),
        "engineering_status": result.get("engineering_status"),
        "learning_status": result.get("learning_status"),
        "performance_goal_status": result.get("performance_goal_status"),
        "profiling_status": result.get("profiling_status"),
        "telemetry_status": result.get("telemetry_status"),
        "bpb_available": result.get("bpb_available"),
        "bpb_unavailable_reason": str(result.get("bpb_unavailable_reason"))[:300] if result.get("bpb_unavailable_reason") else None,
        "scoring_text_form": result.get("scoring_text_form"),
        "training_seconds": result.get("training_seconds"),
        "updates": result.get("updates"),
        "scored_tokens": result.get("scored_tokens"),
        "tokens_per_second": result.get("tokens_per_second"),
        "initial_finewiki_bpb": initial.get("language_macro_bpb"),
        "final_finewiki_bpb": final.get("language_macro_bpb"),
        "initial_mean_text_token_loss": initial.get("mean_text_token_loss"),
        "final_mean_text_token_loss": final.get("mean_text_token_loss"),
        "run_id": _CENTURION_RUN_ID or None,
        "reported_at": _centurion_now(),
    }
    summary = {key: value for key, value in summary.items() if value is not None}
    if len(_centurion_json.dumps(summary).encode("utf-8")) > 8192:
        keep = ("version", "tokenizer", "engineering_status", "learning_status", "training_seconds", "bpb_available", "run_id", "reported_at")
        summary = {key: summary[key] for key in keep if key in summary}
    return summary


def centurion_finish(result=None):
    """Report the final metrics and finish the run as completed."""
    global _CENTURION_FINISHED
    centurion_stop()
    _CENTURION_FINISHED = True
    if not _CENTURION_TOKEN:
        return {"ok": False, "skipped": "CENTURION_RUN_TOKEN is not set"}
    try:
        points = _centurion_metrics(result)
        if points:
            _centurion_post("/metrics", {"points": points})
    except CenturionRunFinished:
        return {"ok": False, "status": "finished"}
    body = {}
    summary = _centurion_summary(result)
    if summary is not None:
        body["result"] = summary
    return _centurion_post("/complete", body)


def centurion_fail(error, result=None):
    """Finish the run as failed."""
    global _CENTURION_FINISHED
    centurion_stop()
    _CENTURION_FINISHED = True
    if not _CENTURION_TOKEN:
        return {"ok": False, "skipped": "CENTURION_RUN_TOKEN is not set"}
    body = {"error": str(error)[:2000]}
    summary = _centurion_summary(result)
    if summary is not None:
        body["result"] = summary
    return _centurion_post("/fail", body)


if _CENTURION_TOKEN and _CENTURION_URL:
    try:
        centurion_flush()
    except Exception:
        pass
    try:
        _centurion_post("/heartbeat", {"status": "running", "message": "notebook started"})
    except CenturionRunFinished:
        _CENTURION_FINISHED = True
    except Exception:
        pass
    if not _CENTURION_FINISHED:
        _CENTURION_THREAD = _centurion_threading.Thread(
            target=_centurion_heartbeat_loop, name="centurion-heartbeat", daemon=True
        )
        _CENTURION_THREAD.start()
elif not _CENTURION_TOKEN:
    print("Centurion reporting disabled: CENTURION_RUN_TOKEN is not set.")
else:
    print("Centurion reporting disabled: CENTURION_RUNNER_URL is not set.")
'''

FINISH_CELL_SOURCE = '''# --- Centurion portal reporter: closing summary ----------------------------
# The run's metrics and closing summary go to the portal; the notebook remains
# single-file. A managed launch that stopped the run leaves this a no-op.
try:
    _centurion_report = centurion_finish(result)
    print("Centurion run report:", _centurion_report.get("status", _centurion_report.get("skipped", "sent")))
except CenturionRunFinished as _centurion_error:
    print("Centurion run report skipped:", _centurion_error)
except Exception as _centurion_error:
    print("Centurion run report deferred:", _centurion_error)
'''


def _notebook_text(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _code_cell(source: str, cell_id: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


def instrument_notebook(notebook: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``notebook`` with the managed-launch reporter cells.

    The reporter cell goes after the cell that reads ``HF_TOKEN`` (before any
    preparation), so the run starts reporting before it downloads the corpus.
    The closing cell goes after the cell that loads ``result.json``. The
    notebook stays single-file: the reporter is inline and does nothing unless
    the managed launch exported ``CENTURION_RUN_TOKEN``.
    """
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("a notebook is a JSON object with a 'cells' list")
    instrumented = json.loads(json.dumps(notebook))
    cells = instrumented["cells"]
    if any("centurion_finish" in _notebook_text(cell) for cell in cells):
        return instrumented

    auth = next(
        (
            index
            for index, cell in enumerate(cells)
            if "userdata" in _notebook_text(cell) and "HF_TOKEN" in _notebook_text(cell)
        ),
        None,
    )
    if auth is None:
        raise ValueError("no cell reads HF_TOKEN through userdata; cannot place the reporter cell")
    result = next(
        (
            index
            for index, cell in enumerate(cells)
            if 'result = json.loads((OUTPUT / "result.json")' in _notebook_text(cell)
        ),
        None,
    )
    if result is None:
        raise ValueError("no cell reads OUTPUT/result.json; cannot place the closing report cell")

    cells.insert(auth + 1, _code_cell(NOTEBOOK_REPORTER_CELL, "centurion-reporter"))
    cells.insert(result + 2, _code_cell(FINISH_CELL_SOURCE, "centurion-finish"))
    return instrumented


def instrument_notebook_file(path: str | os.PathLike[str], output: str | os.PathLike[str] | None = None) -> Path:
    """Instrument a notebook on disk; write ``<name>_portal.ipynb`` by default."""
    source = Path(path).expanduser()
    notebook = json.loads(source.read_text(encoding="utf-8"))
    instrumented = instrument_notebook(notebook)
    destination = Path(output).expanduser() if output else source.with_name(source.stem + "_portal.ipynb")
    destination.write_text(json.dumps(instrumented, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return destination


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Instrument or report a Tokenizer Lab notebook run")
    parser.add_argument("notebook", help="Notebook to instrument")
    parser.add_argument("--output", help="Destination; defaults to <name>_portal.ipynb")
    arguments = parser.parse_args(argv)
    destination = instrument_notebook_file(arguments.notebook, arguments.output)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
