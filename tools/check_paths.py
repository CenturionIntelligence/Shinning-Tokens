#!/usr/bin/env python3
"""Fail when a tracked file carries an absolute workstation path.

Absolute paths make records machine-specific: `/Users/...` and `/home/runner/...`
leak into released evidence and break reproducibility checks elsewhere. The
frozen cohorts already contain some, recorded in `tools/path_scrub_baseline.json`;
that file is the only allowance, and it may shrink but not grow.

    python tools/check_paths.py            # check tracked files
    python tools/check_paths.py --update   # rewrite the baseline (review the diff!)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools/path_scrub_baseline.json"
TEXT_SUFFIXES = {
    ".json",
    ".md",
    ".py",
    ".js",
    ".yml",
    ".yaml",
    ".toml",
    ".txt",
    ".csv",
    ".cff",
    ".html",
    ".css",
}
MARKERS = ("/Users/", "/home/runner/")
# This file and its baseline spell the markers out on purpose.
SKIP = {"tools/check_paths.py", "tools/path_scrub_baseline.json"}


def tracked_files():
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode()
    return [name for name in out.split("\0") if name]


def count_markers():
    found = Counter()
    for name in tracked_files():
        path = ROOT / name
        if name in SKIP or path.suffix not in TEXT_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(errors="ignore")
        hits = sum(text.count(marker) for marker in MARKERS)
        if hits:
            found[name] = hits
    return found


def load_baseline():
    if not BASELINE.is_file():
        return {}
    return json.loads(BASELINE.read_text())["accepted"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="rewrite the baseline from the current tree")
    args = parser.parse_args(argv)

    found = count_markers()
    if args.update:
        doc = {
            "schema_version": "1.0",
            "note": (
                "Absolute workstation paths already committed in frozen evidence. The scrub "
                "check fails when a tracked file outside this baseline contains /Users/ or "
                "/home/runner/, or when a baselined file grows new occurrences. Frozen cohorts "
                "are evidence: they are accepted here, not rewritten."
            ),
            "accepted": dict(sorted(found.items())),
        }
        BASELINE.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"baseline updated: {len(found)} files, {sum(found.values())} occurrences")
        return 0

    accepted = load_baseline()
    problems = []
    for name, hits in sorted(found.items()):
        if name not in accepted:
            problems.append(f"new absolute path in {name} ({hits} occurrence(s))")
        elif hits > accepted[name]:
            problems.append(f"{name}: {hits} occurrences, baseline allows {accepted[name]}")
    for name in sorted(accepted):
        if name not in found:
            print(f"note: {name} no longer contains absolute paths; shrink the baseline with --update")

    if problems:
        for problem in problems:
            print(f"FAILED {problem}", file=sys.stderr)
        return 1
    print(f"ok: {len(found)} baselined file(s), no new absolute paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
