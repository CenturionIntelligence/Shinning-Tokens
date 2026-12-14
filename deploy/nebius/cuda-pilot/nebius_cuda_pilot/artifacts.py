"""Artifact-prefix storage for large pilot outputs.

Large outputs (training log, checkpoints, full result, batch policy) are only
written under `CENTURION_ARTIFACT_PREFIX` (or `PILOT_ARTIFACT_PREFIX`), which
may be a local mounted path, a `file://` URL, or an `s3://bucket/prefix` URL.
The small `result.json` goes to the local output directory and, when enabled,
also under the artifact prefix.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse


class ArtifactError(RuntimeError):
    pass


def artifact_prefix_from_env() -> str:
    return (
        os.environ.get("CENTURION_ARTIFACT_PREFIX")
        or os.environ.get("PILOT_ARTIFACT_PREFIX")
        or ""
    )


def resolve_prefix(prefix: str) -> str:
    """Accept s3://, file://, an absolute/relative path, or the Nebius env form.

    Nebius Serverless jobs may set:
      CENTURION_ARTIFACT_BUCKET + CENTURION_ARTIFACT_PREFIX=runs/<run>/<attempt>/
      CENTURION_ARTIFACT_ENDPOINT=https://storage.uk-south2.nebius.cloud
    or mount the bucket at /artifacts and pass a relative runs/... prefix.
    """
    prefix = (prefix or "").rstrip("/")
    if not prefix:
        return ""
    if prefix.startswith(("s3://", "file://")):
        return prefix
    bucket = os.environ.get("CENTURION_ARTIFACT_BUCKET", "")
    if bucket and not prefix.startswith("/"):
        return "s3://" + bucket + "/" + prefix.lstrip("/")
    if prefix.startswith("/"):
        return prefix
    mount = os.environ.get("CENTURION_ARTIFACT_MOUNT") or "/artifacts"
    base = Path(mount) if Path(mount).is_dir() else Path.cwd()
    return str(base / prefix) if prefix else str(base)


class ArtifactStore:
    def __init__(self, prefix: str | None, log=print):
        raw_prefix = prefix if prefix is not None else artifact_prefix_from_env()
        self.prefix = resolve_prefix(raw_prefix)
        self.log = log
        self.written: dict[str, dict] = {}
        self._s3 = None
        if not self.prefix:
            raise ArtifactError(
                "An artifact prefix is required; set CENTURION_ARTIFACT_PREFIX "
                "(local path, file://, or s3://bucket/prefix) or CENTURION_ARTIFACT_BUCKET + prefix."
            )
        parsed = urlparse(self.prefix)
        self.scheme = parsed.scheme if parsed.scheme in ("s3", "file") else ""
        self.endpoint_url = os.environ.get("CENTURION_ARTIFACT_ENDPOINT") or None
        self.region_name = os.environ.get("CENTURION_ARTIFACT_REGION") or os.environ.get("AWS_DEFAULT_REGION") or None
        if self.scheme == "s3":
            self.bucket = parsed.netloc
            self.key_prefix = parsed.path.lstrip("/")
            if not self.bucket:
                raise ArtifactError("s3 artifact prefix has no bucket: " + self.prefix)
            self._local_root = Path(tempfile.mkdtemp(prefix="pilot-artifacts-"))
        elif self.scheme == "file":
            self._local_root = Path(parsed.path)
            self._local_root.mkdir(parents=True, exist_ok=True)
        else:
            # Plain paths are local directories (mounted bucket or local disk).
            self._local_root = Path(self.prefix)
            self._local_root.mkdir(parents=True, exist_ok=True)
        self.local = self.scheme != "s3"

    # -- helpers ---------------------------------------------------------
    def _s3_client(self):
        if self._s3 is None:
            try:
                import boto3  # type: ignore
            except ImportError as error:  # pragma: no cover - only on s3 runs
                raise ArtifactError(
                    "s3:// artifact prefix requires boto3 in the runtime image"
                ) from error
            from botocore.config import Config

            addressing = os.environ.get("CENTURION_ARTIFACT_ADDRESSING_STYLE", "path")
            config = Config(s3={"addressing_style": addressing})
            self._s3 = boto3.client("s3", endpoint_url=self.endpoint_url,
                                    region_name=self.region_name, config=config)
        return self._s3

    def _local_path(self, relative: str) -> Path:
        relative = relative.lstrip("/")
        path = self._local_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _record(self, relative: str, size: int, digest: str | None = None):
        self.written[relative] = {"bytes": int(size), "sha256": digest}

    def _digest(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _upload(self, local_path: Path, relative: str):
        key = (self.key_prefix + "/" + relative.lstrip("/")) if self.key_prefix else relative.lstrip("/")
        self._s3_client().upload_file(str(local_path), self.bucket, key)
        return "s3://" + self.bucket + "/" + key

    # -- writes ----------------------------------------------------------
    def write_bytes(self, relative: str, payload: bytes) -> str:
        path = self._local_path(relative)
        path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        if self.scheme == "s3":
            uri = self._upload(path, relative)
            try:
                path.unlink()
            except OSError:
                pass
        else:
            uri = str(path)
        self._record(relative, len(payload), digest)
        return uri

    def write_text(self, relative: str, text: str) -> str:
        return self.write_bytes(relative, text.encode("utf-8"))

    def write_json(self, relative: str, value, *, compact: bool = False) -> str:
        if compact:
            text = json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n"
        else:
            text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        return self.write_text(relative, text)

    def write_file(self, relative: str, source: str | Path) -> str:
        source = Path(source)
        path = self._local_path(relative)
        if source.resolve() != path.resolve():
            shutil.copyfile(source, path)
        digest = self._digest(path)
        size = path.stat().st_size
        if self.scheme == "s3":
            uri = self._upload(path, relative)
            try:
                path.unlink()
            except OSError:
                pass
        else:
            uri = str(path)
        self._record(relative, size, digest)
        return uri

    def open_text(self, relative: str):
        """Open a local text stream that is uploaded when the context closes."""
        path = self._local_path(relative)

        class _Stream:
            def __init__(self, inner, outer, rel, local):
                self._inner = inner
                self._outer = outer
                self._rel = rel
                self._local = local

            def __enter__(self):
                return self._inner.__enter__()

            def __exit__(self, exc_type, exc, tb):
                result = self._inner.__exit__(exc_type, exc, tb)
                if exc_type is None:
                    digest = self._outer._digest(self._local)
                    size = self._local.stat().st_size
                    if self._outer.scheme == "s3":
                        self._outer._upload(self._local, self._rel)
                        try:
                            self._local.unlink()
                        except OSError:
                            pass
                    self._outer._record(self._rel, size, digest)
                return result

        return _Stream(path.open("w", encoding="utf-8"), self, relative, path)

    def write_jsonl(self, relative: str, rows: list[dict]) -> str:
        text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
        return self.write_text(relative, text)

    def manifest(self) -> dict:
        return {"prefix": self.prefix, "files": self.written}
