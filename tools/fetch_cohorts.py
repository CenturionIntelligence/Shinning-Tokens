#!/usr/bin/env python3
"""Restore frozen measurement cohorts from their published release assets.

The repository tracks `results/v*/hub.json.gz` and `results/cohorts.json`, but a
regeneration workflow (publish_expanded, publish_references, verify) expects the
plain `results/v*/hub.json`. Those plain aggregates are release assets, not git
objects, so this tool downloads them and verifies the SHA-256 recorded in the
manifest before writing anything.

    python tools/fetch_cohorts.py --check          # report what is present
    python tools/fetch_cohorts.py                 # fetch what is missing
    python tools/fetch_cohorts.py --release v0.2.3
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "godkdf/Shinning-Tokens"
DEFAULT_RELEASE = "v0.2.3"


def manifest():
    return json.loads((ROOT / "results/cohorts.json").read_text())


def asset_name(version):
    return f"hub-{version}.json.gz"


def asset_url(entry, repo, release):
    for asset in entry.get("assets", []):
        if asset.get("url"):
            return asset["url"]
    return f"https://github.com/{repo}/releases/download/{release}/{asset_name(entry['version'])}"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", default=DEFAULT_RELEASE, help=f"release tag (default {DEFAULT_RELEASE})")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repository (default {DEFAULT_REPO})")
    parser.add_argument("--check", action="store_true", help="only report missing or mismatched cohorts")
    args = parser.parse_args(argv)

    doc = manifest()
    failures = []
    for entry in doc["cohorts"]:
        version = entry["version"]
        target = ROOT / f"results/{version}/hub.json"
        expected = entry["hub_sha256"]
        if target.is_file():
            actual = sha256_file(target)
            state = "ok" if actual == expected else "MISMATCH"
            print(f"{version}: {state} {target.relative_to(ROOT)} {actual[:12]}")
            if state != "ok":
                failures.append(f"{version}: local hash {actual} != manifest {expected}")
            continue
        if args.check:
            print(f"{version}: missing {target.relative_to(ROOT)}")
            continue

        url = asset_url(entry, args.repo, args.release)
        print(f"{version}: downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
        except Exception as error:
            failures.append(f"{version}: download failed ({error})")
            continue
        try:
            raw = gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload
        except OSError:
            raw = payload
        actual = sha256_bytes(raw)
        if actual != expected:
            failures.append(f"{version}: downloaded hash {actual} != manifest {expected}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            temp.write(raw)
            temp_path = Path(temp.name)
        temp_path.replace(target)
        print(f"{version}: restored {target.relative_to(ROOT)} ({len(raw) / 1e6:.1f} MB)")

    if failures:
        for failure in failures:
            print(f"FAILED {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
