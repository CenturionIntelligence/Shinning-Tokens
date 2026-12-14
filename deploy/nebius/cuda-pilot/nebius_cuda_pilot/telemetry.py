"""Direct Centurion runner API telemetry for the CUDA pilot.

The Colab managed launch uses `centurion_reporter.py` to spool telemetry and
lets the portal poll it. A Nebius Serverless job has no Colab session, so this
module talks to the same five `/api/v1/runner` endpoints directly:

    POST {base}/api/v1/runner/heartbeat
    POST {base}/api/v1/runner/metrics
    POST {base}/api/v1/runner/events
    POST {base}/api/v1/runner/complete
    POST {base}/api/v1/runner/fail

The token is a run-scoped `tr_...` runner token. It is read from
`CENTURION_RUNNER_TOKEN` (the portal docs also use `CENTURION_RUN_TOKEN`), is
never logged, and a `409` response means the run was cancelled or finished:
the caller raises `RunCancelled` and stops work.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request

METRIC_BATCH_LIMIT = 5000
EVENT_MESSAGE_LIMIT = 2000
RESULT_BYTES_LIMIT = 8 * 1024


class TelemetryError(RuntimeError):
    """A runner API call failed with a non-terminal error."""


class RunCancelled(RuntimeError):
    """The portal reports the run is cancelled or already terminal (409)."""


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def runner_token_from_env() -> str:
    return (
        os.environ.get("CENTURION_RUNNER_TOKEN")
        or os.environ.get("CENTURION_RUN_TOKEN")
        or ""
    )


def portal_url_from_env() -> str:
    return os.environ.get("CENTURION_PORTAL_URL", "").rstrip("/")


class TelemetryClient:
    """Thread-safe runner API client with a background heartbeat thread."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        heartbeat_seconds: float = 20.0,
        timeout: float = 15.0,
        log=print,
    ):
        self.base_url = (base_url if base_url is not None else portal_url_from_env()).rstrip("/")
        self._token = token if token is not None else runner_token_from_env()
        self.heartbeat_seconds = max(2.0, float(heartbeat_seconds))
        self.timeout = float(timeout)
        self._log = log
        self.enabled = bool(self.base_url and self._token)
        self._lock = threading.Lock()
        self._points: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._heartbeat_message = ""
        self.cancelled = threading.Event()
        self._terminal = False
        self.requests = 0
        if not self.enabled:
            self._log("[telemetry] disabled (CENTURION_PORTAL_URL / runner token not set)")

    # -- transport -------------------------------------------------------
    def _post(self, path: str, payload: dict):
        if not self.enabled:
            return None
        url = self.base_url + path
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": "Bearer " + self._token,
                "Content-Type": "application/json",
                "User-Agent": "centurion-cuda-pilot",
            },
        )
        with self._lock:
            self.requests += 1
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8", errors="replace")[:500]
            except OSError:
                pass
            if error.code == 409:
                self.cancelled.set()
                raise RunCancelled(detail or "run is cancelled or terminal") from error
            if error.code == 401:
                raise TelemetryError("runner token rejected (401): " + detail) from error
            raise TelemetryError(
                "runner API %s returned HTTP %s: %s" % (path, error.code, detail)
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise TelemetryError("runner API %s unreachable: %s" % (path, error)) from error

    # -- public API ------------------------------------------------------
    def heartbeat(self, status: str = "running", message: str = "", **fields):
        if not self.enabled:
            return None
        payload = {"status": status}
        if message:
            payload["message"] = message[:EVENT_MESSAGE_LIMIT]
        for key in ("colab_runtime_id", "colab_session_id", "colab_execution_id"):
            if fields.get(key):
                payload[key] = fields[key]
        return self._post("/api/v1/runner/heartbeat", payload)

    def event(self, message: str, kind: str = "phase"):
        if not self.enabled:
            return None
        return self._post(
            "/api/v1/runner/events",
            {"kind": kind, "message": str(message)[:EVENT_MESSAGE_LIMIT]},
        )

    def metric(self, name: str, step: int, value: float, ts: str | None = None):
        if not self.enabled:
            return
        if value is None:
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if value != value or value in (float("inf"), float("-inf")):
            return
        with self._lock:
            self._points.append(
                {
                    "metric_name": str(name),
                    "step": max(0, int(step)),
                    "ts": ts or now_utc(),
                    "value": value,
                }
            )
            if len(self._points) >= METRIC_BATCH_LIMIT:
                batch = self._points[:METRIC_BATCH_LIMIT]
                del self._points[:METRIC_BATCH_LIMIT]
            else:
                batch = None
        if batch:
            self.flush_metrics(batch)

    def flush_metrics(self, points: list[dict] | None = None):
        if not self.enabled:
            return None
        with self._lock:
            if points is None:
                points = self._points[:METRIC_BATCH_LIMIT]
                del self._points[:METRIC_BATCH_LIMIT]
        if not points:
            return None
        return self._post("/api/v1/runner/metrics", {"points": points})

    def start_heartbeat(self, message: str = "container running"):
        if not self.enabled or self._thread is not None:
            return
        self._heartbeat_message = message
        try:
            self.heartbeat(status="running", message=message)
        except (TelemetryError, RunCancelled) as error:
            self._log("[telemetry] initial heartbeat failed: %s" % error)

        def loop():
            while not self._stop.wait(self.heartbeat_seconds):
                try:
                    self.heartbeat(status="running")
                except RunCancelled:
                    return
                except TelemetryError as error:
                    self._log("[telemetry] heartbeat failed: %s" % error)

        self._thread = threading.Thread(target=loop, name="centurion-heartbeat", daemon=True)
        self._thread.start()

    def stop_heartbeat(self):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _terminal_result(self, result: dict | None) -> dict:
        if result is None:
            return {}
        payload = {"result": result}
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) <= RESULT_BYTES_LIMIT:
            return payload
        # Keep the terminal call valid; the full result remains in the artifact prefix.
        trimmed = {
            key: value
            for key, value in result.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        while trimmed and len(json.dumps({"result": trimmed}, allow_nan=False).encode("utf-8")) > RESULT_BYTES_LIMIT:
            trimmed.pop(next(reversed(trimmed)))
        return {"result": trimmed}

    def complete(self, result: dict):
        if not self.enabled or self._terminal:
            return None
        self.flush_metrics()
        payload = self._terminal_result(result)
        response = self._post("/api/v1/runner/complete", payload)
        self._terminal = True
        self.stop_heartbeat()
        return response

    def fail(self, error: str, result: dict | None = None):
        if not self.enabled or self._terminal:
            return None
        try:
            self.flush_metrics()
        except (TelemetryError, RunCancelled):
            pass
        payload = self._terminal_result(result)
        payload["error"] = str(error)[:EVENT_MESSAGE_LIMIT]
        response = self._post("/api/v1/runner/fail", payload)
        self._terminal = True
        self.stop_heartbeat()
        return response

    def close(self):
        self.stop_heartbeat()
