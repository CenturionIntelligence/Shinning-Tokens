#!/usr/bin/env python3
"""Audit the licence of every direct dependency against THIRD_PARTY.md.

The project accepts a permissive set without review; a copyleft licence passes
only when `THIRD_PARTY.md` documents the package and why it is acceptable. An
unresolvable or unlisted licence fails, so a new dependency cannot arrive
without a recorded term.

    python tools/check_licenses.py           # audit the installed environment
    python tools/check_licenses.py --list    # print the table and exit 0
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "tools/license_policy.json"
THIRD_PARTY = ROOT / "THIRD_PARTY.md"
SPLIT = re.compile(r"\s+(?:AND|OR|WITH)\s+|[()]", re.IGNORECASE)


def declared_packages():
    """(name, optional) for every dependency declared in pyproject.toml."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    found = {}
    for spec in project["dependencies"]:
        found[re.split(r"[<>=!~\[ ;]", spec)[0].strip()] = False
    for extra in project.get("optional-dependencies", {}).values():
        for spec in extra:
            found.setdefault(re.split(r"[<>=!~\[ ;]", spec)[0].strip(), True)
    return sorted(found.items())


def license_terms(distribution):
    """Every licence token we can attribute to a distribution."""
    meta = metadata.metadata(distribution)
    policy = json.loads(POLICY.read_text())
    normalize = {key.lower(): value for key, value in policy["normalize"].items()}
    raw = []
    expression = meta.get("License-Expression")
    if expression:
        raw.append(expression)
    license_field = (meta.get("License") or "").strip()
    if license_field:
        raw.append(license_field.splitlines()[0])
    for classifier in meta.get_all("Classifier") or []:
        if classifier.startswith("License ::"):
            raw.append(classifier.split("::")[-1].strip())
    terms = set()
    for value in raw:
        value = normalize.get(value.lower(), value)
        for token in SPLIT.split(value):
            token = token.strip()
            if token and not token.lower().startswith("see "):
                terms.add(token)
    return terms


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print the table even when everything passes")
    args = parser.parse_args(argv)

    policy = json.loads(POLICY.read_text())
    allowed = {term.lower() for term in policy["allowed"]}
    review = {term.lower(): reason for term, reason in policy["review"].items()}
    documentation = THIRD_PARTY.read_text().lower()

    problems = []
    rows = []
    packages = declared_packages()
    for name, optional in packages:
        try:
            terms = license_terms(name)
        except metadata.PackageNotFoundError:
            if optional:
                print(f"{name}: optional extra not installed; skipped")
            else:
                problems.append(f"{name}: declared but not installed; run `make sync`")
            continue
        if not terms:
            problems.append(f"{name}: no licence metadata; add it to THIRD_PARTY.md and the policy")
            continue
        for term in sorted(terms):
            key = term.lower()
            if key in allowed:
                state = "ok"
            elif key in review:
                if name.lower() in documentation:
                    state = "review-documented"
                else:
                    state = "review-MISSING-DOC"
                    problems.append(f"{name}: {term} is review-only but not documented in THIRD_PARTY.md")
            else:
                state = "NOT-ALLOWED"
                problems.append(f"{name}: {term} is not in the allowlist")
            rows.append((name, term, state))

    width = max((len(name) for name, _, _ in rows), default=4)
    for name, term, state in rows:
        print(f"{name:{width}}  {term:22}  {state}")

    if problems:
        for problem in problems:
            print(f"FAILED {problem}", file=sys.stderr)
        return 1
    if not args.list:
        print(f"ok: {len(rows)} licence term(s) across {len(packages)} direct dependencies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
