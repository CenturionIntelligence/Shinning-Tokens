"""Canonical records and atomic outputs. Never normalize text implicitly."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from collections.abc import Iterable
from pathlib import Path

ENV_ROOT = "TOKENIZER_LAB_ROOT"


def _resolve_root() -> Path:
    """The workspace that holds configs/, results/ and site/.

    `TOKENIZER_LAB_ROOT` wins, so a wheel installed into a virtualenv can point at
    a data workspace. Otherwise walk up from this module to the checkout root,
    and fall back to the working directory for an installed package.
    """
    override = os.environ.get(ENV_ROOT)
    if override:
        return Path(override).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "tokenizer_lab").is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = _resolve_root()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def read_json(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":") if compact else None,
            indent=None if compact else 2,
        )
        + "\n"
    ).encode("utf-8")
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(raw)
    os.replace(temp, path)


def write_jsonl(path, rows: Iterable[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as raw:
        stream = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) if path.suffix == ".gz" else raw
        with io.TextIOWrapper(stream, encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


def cohort_manifest(root):
    """The tracked description of the frozen measurement cohorts."""
    path = root / "results/cohorts.json"
    return read_json(path) if path.is_file() else {"cohorts": [], "current": None}


def current_cohort_version(root):
    manifest = cohort_manifest(root)
    if manifest["cohorts"]:
        return manifest["current"] or manifest["cohorts"][-1]["version"]
    # Fallback for a workspace that has plain aggregates but no manifest yet.
    candidates = [p.parent.name for p in (root / "results").glob("v*/hub.json")]
    if candidates:
        candidates.sort(key=lambda v: tuple(int(part) for part in v[1:].split(".")))
        return candidates[-1]
    raise FileNotFoundError("results/cohorts.json is missing; cannot locate a cohort hub")


def read_cohort_hub(root, version=None):
    """Read a cohort hub: prefer a local plain copy, fall back to the tracked .gz."""
    version = version or current_cohort_version(root)
    plain = root / f"results/{version}/hub.json"
    if plain.is_file():
        return read_json(plain)
    entry = next((c for c in cohort_manifest(root)["cohorts"] if c["version"] == version), None)
    if entry and (root / entry["compressed"]).is_file():
        return read_json(root / entry["compressed"])
    raise FileNotFoundError(
        f"no hub for cohort {version}; run `python tools/fetch_cohorts.py` to restore the release assets"
    )


def cohort_hub_hash(root, version=None):
    """SHA-256 of the decompressed hub, matching the inherited audit chain."""
    version = version or current_cohort_version(root)
    plain = root / f"results/{version}/hub.json"
    if plain.is_file():
        return file_hash(plain)
    entry = next((c for c in cohort_manifest(root)["cohorts"] if c["version"] == version), None)
    if entry and entry.get("hub_sha256"):
        return entry["hub_sha256"]
    if entry and (root / entry["compressed"]).is_file():
        with gzip.open(root / entry["compressed"], "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    raise FileNotFoundError(f"no hub for cohort {version}; run `python tools/fetch_cohorts.py`")


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc


def validate_text_record(row):
    raw = row["text"].encode("utf-8", errors="strict")
    if row.get("sha256") and row["sha256"] != sha256(raw):
        raise ValueError(f"Text hash mismatch: {row.get('id')}")
    if row.get("utf8_bytes") is not None and row["utf8_bytes"] != len(raw):
        raise ValueError(f"Byte count mismatch: {row.get('id')}")
    return raw
