#!/usr/bin/env python3
"""Fail when a tracked file contains something shaped like a credential.

This is a tripwire, not a full scanner: it catches the token shapes this project
can plausibly leak (Hugging Face, GitHub, AWS, Slack, OpenAI-style keys and
private-key blocks) and it runs with no dependencies or network access, so it
gates every push.

    python tools/check_secrets.py
    python tools/check_secrets.py --all    # scan untracked files too (slower)
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "node_modules", ".cache", ".uvcache", ".uvtools"}

RULES = {
    "huggingface-token": rb"hf_[A-Za-z0-9]{25,}",
    "github-token": rb"gh[pousr]_[A-Za-z0-9]{25,}",
    "aws-access-key": rb"AKIA[0-9A-Z]{16}",
    "slack-token": rb"xox[baprs]-[A-Za-z0-9-]{10,}",
    "openai-style-key": rb"sk-[A-Za-z0-9]{20,}",
    "private-key-block": rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
}


def tracked_files():
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode()
    return [name for name in out.split("\0") if name]


def untracked_files():
    out = subprocess.check_output(["git", "ls-files", "-z", "--others", "--exclude-standard"], cwd=ROOT).decode()
    return [name for name in out.split("\0") if name]


def scan(names):
    findings = []
    for name in names:
        path = ROOT / name
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        for rule, pattern in RULES.items():
            match = re.search(pattern, data)
            if match:
                findings.append((name, rule, match.group(0)[:8].decode("utf8", "replace")))
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="also scan untracked files")
    args = parser.parse_args(argv)

    names = tracked_files() + (untracked_files() if args.all else [])
    findings = scan(names)
    if findings:
        for name, rule, prefix in findings:
            print(f"FAILED {name}: looks like a {rule} ({prefix}...)", file=sys.stderr)
        return 1
    print(f"ok: no credential-shaped content in {len(names)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
