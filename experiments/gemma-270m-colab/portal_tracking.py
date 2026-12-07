"""Track a Gemma-270M Colab training pilot in the Centurion portal.

Standalone (standard library only) so a notebook can upload or paste this file
without installing the repository. The portal ingestion API is the only write
path; nothing here stores weights, corpus text or notebook contents.

Typical notebook use::

    from portal_tracking import ColabTracker

    tracker = ColabTracker("jais", "gemma_270m_colab_v5e1_V4_10_1__jais.ipynb")
    tracker.start()
    tracker.metric("finewiki_bpb", step=1200, value=1.941)
    tracker.finish(gpu_hours=1.23)

Set ``CENTURION_PORTAL_TOKEN`` (and optionally ``CENTURION_PORTAL_URL``) in the
Colab secrets panel; the tracker reads it from the environment first and from
``google.colab.userdata`` second.
"""

from __future__ import annotations

import json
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
