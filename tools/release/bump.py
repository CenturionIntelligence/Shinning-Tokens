#!/usr/bin/env python3
"""Set the next application version in every release location, or check they agree.

The application version is single-sourced from ``[project].version`` in
``pyproject.toml``. A release updates every location and prepends the changelog
section in one command::

    uv run python tools/release/bump.py 0.3.0 --note "Added ..." --note "Fixed ..."
    uv run python tools/release/bump.py --check

Locations kept in sync: ``pyproject.toml``, ``CITATION.cff``, ``CHANGELOG.md``
(newest heading), ``uv.lock`` (the editable project package),
``src/tokenizer_lab/__init__.py``, ``README.md`` and ``docs/RELEASE.md``.

``--check`` exits non-zero and reports every drifting file and line, so version
skew fails in a local ``make release-check`` and in CI. This tool is stdlib-only
and never runs git: tags and GitHub releases remain explicit human actions.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# SemVer 2.0.0, including optional pre-release and build metadata.
VERSION = r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
SEMVER = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
PENDING_NOTE = "_Pending release notes._"


class ReleaseError(Exception):
    """A release location is missing, malformed or would be bumped backwards."""


def project(root: Path) -> dict:
    return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def project_name(root: Path) -> str:
    return project(root)["name"]


def current_version(root: Path) -> str:
    return project(root)["version"]


def semver_key(version: str) -> tuple:
    """Sort key implementing SemVer precedence (pre-release sorts before release)."""
    core, _, rest = version.partition("-")
    major, minor, patch = (int(part) for part in core.split("."))
    prerelease = []
    for part in rest.split("+", 1)[0].split("."):
        if part:
            prerelease.append((0, int(part)) if part.isdigit() else (1, part))
    return (major, minor, patch, 0 if prerelease else 1, prerelease)


def sync_targets(root: Path) -> list[tuple[str, str, str]]:
    """(path, description, regex) for every literal version reference.

    Each regex has exactly one ``version`` group. ``README.md`` and
    ``docs/RELEASE.md`` use anchored patterns so historical tag names and cohort
    labels (for example ``v0.1``/``v0.4``) are never rewritten.
    """
    package = re.escape(project_name(root))
    return [
        ("CITATION.cff", "citation version", rf"(?m)^version: (?P<version>{VERSION})\s*$"),
        (
            "uv.lock",
            "locked project package",
            rf'(?ms)^\[\[package\]\]\nname = "{package}"\nversion = "(?P<version>{VERSION})"',
        ),
        ("src/tokenizer_lab/__init__.py", "package __version__", rf'(?m)^__version__ = "(?P<version>{VERSION})"$'),
        ("README.md", "release line", rf"\*\*Release (?P<version>{VERSION}) ·"),
        ("README.md", "starter ZIP name", rf"\*\*(?P<version>{VERSION}) starter ZIP"),
        ("README.md", "application version", rf"application version \*\*(?P<version>{VERSION})\*\*"),
        ("docs/RELEASE.md", "document title", rf"(?m)^# Prepare and publish release (?P<version>{VERSION})$"),
        ("docs/RELEASE.md", "application version", rf"Application \*\*(?P<version>{VERSION})\*\*"),
        (
            "docs/RELEASE.md",
            "artifact filenames",
            rf"tokenizer-lab-(?P<version>{VERSION})-(?:source|starter|explorer)",
        ),
    ]


def replace_project_version(text: str, new: str) -> str:
    header = re.search(r"(?m)^\[project\][ \t]*$", text)
    if header is None:
        raise ReleaseError("pyproject.toml has no [project] section")
    tail = text[header.end() :]
    following = re.search(r"(?m)^\[", tail)
    end = header.end() + (following.start() if following else len(tail))
    body = text[header.end() : end]
    updated, count = re.subn(rf'(?m)^version = "(?P<version>{VERSION})"$', f'version = "{new}"', body, count=1)
    if count != 1:
        raise ReleaseError("pyproject.toml [project] has no version line")
    return text[: header.end()] + updated + text[end:]


def _replace_version(match: re.Match[str], new: str) -> str:
    whole = match.group(0)
    start = match.start("version") - match.start()
    end = match.end("version") - match.start()
    return whole[:start] + new + whole[end:]


def changelog_heading(text: str) -> tuple[str | None, int, str]:
    """Return (version, line number, title) for the newest ``##`` section."""
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.startswith("## "):
            continue
        title = line[3:].strip()
        match = re.match(rf"^(?P<version>{VERSION})\b", title)
        return (match.group("version") if match else None), line_number, title
    return None, 0, ""


def check(root: Path) -> int:
    current = current_version(root)
    problems: list[str] = []
    references = 0
    paths: set[str] = {"pyproject.toml"}

    for path, description, pattern in sync_targets(root):
        file = root / path
        if not file.is_file():
            problems.append(f"{path}: missing")
            continue
        text = file.read_text(encoding="utf-8")
        matches = list(re.finditer(pattern, text))
        if not matches:
            problems.append(f"{path}: {description} not found (expected {current})")
            continue
        paths.add(path)
        for match in matches:
            references += 1
            found = match.group("version")
            if found != current:
                line = text.count("\n", 0, match.start("version")) + 1
                problems.append(f"{path}:{line}: {description} is {found}, expected {current}")

    changelog = root / "CHANGELOG.md"
    if changelog.is_file():
        text = changelog.read_text(encoding="utf-8")
        found, line, title = changelog_heading(text)
        if found is None:
            problems.append(f"CHANGELOG.md:{line}: newest section {title!r} has no released version")
        elif found != current:
            problems.append(f"CHANGELOG.md:{line}: newest section is {found}, expected {current}")
        else:
            references += 1
            paths.add("CHANGELOG.md")
    else:
        problems.append("CHANGELOG.md: missing")

    if problems:
        print("release version drift:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            f"  pyproject.toml is the source of truth ({current}); "
            "run tools/release/bump.py <version> or fix the files above.",
            file=sys.stderr,
        )
        return 1

    print(f"release versions agree at {current}: {references} references across {len(paths)} files")
    return 0


def update_changelog(text: str, new: str, release_date: str, notes: list[str]) -> tuple[str, str]:
    heading = f"## {new} — {release_date}"
    bullets = "\n".join(f"- {note.strip()}" for note in notes)
    unreleased = re.search(r"(?m)^## Unreleased\b[^\n]*$", text)

    if unreleased is not None:
        tail = text[unreleased.end() :]
        following = re.search(r"(?m)^## ", tail)
        section_body = tail[: following.start()] if following else tail
        if bullets:
            replacement = f"{heading}\n\n{bullets}"
        elif section_body.strip():
            replacement = heading
        else:
            replacement = f"{heading}\n\n- {PENDING_NOTE}"
        mode = (
            "promoted the Unreleased section"
            if (notes or section_body.strip())
            else "released an empty Unreleased section"
        )
        return text[: unreleased.start()] + replacement + text[unreleased.end() :], f"{mode} as {heading!r}"

    marker = re.search(r"(?m)^# Changelog[ \t]*$", text)
    if marker is None:
        raise ReleaseError("CHANGELOG.md has no `# Changelog` heading")
    body = bullets or f"- {PENDING_NOTE}"
    remainder = text[marker.end() :].lstrip("\n")
    section = f"\n\n{heading}\n\n{body}\n\n"
    detail = f"inserted {heading!r} with {len(notes)} note(s)" if notes else f"inserted {heading!r} (pending notes)"
    return text[: marker.end()] + section + remainder, detail


def bump(root: Path, new: str, notes: list[str], release_date: str) -> int:
    current = current_version(root)
    if not SEMVER.match(new):
        raise ReleaseError(f"{new!r} is not a semantic version (expected MAJOR.MINOR.PATCH)")
    if semver_key(new) <= semver_key(current):
        raise ReleaseError(f"new version {new} must be greater than current {current}")

    edits: dict[Path, str] = {}
    changes: dict[str, str] = {}
    errors: list[str] = []

    pyproject = root / "pyproject.toml"
    try:
        edits[pyproject] = replace_project_version(pyproject.read_text(encoding="utf-8"), new)
        changes["pyproject.toml"] = f"version {current} -> {new}"
    except ReleaseError as error:
        errors.append(str(error))

    counts: dict[str, int] = {}
    for path, description, pattern in sync_targets(root):
        file = root / path
        if not file.is_file():
            errors.append(f"{path}: missing ({description})")
            continue
        text = edits.get(file) or file.read_text(encoding="utf-8")
        updated, count = re.subn(pattern, lambda match: _replace_version(match, new), text)
        if count == 0:
            errors.append(f"{path}: {description} not found; refusing a partial bump")
            continue
        edits[file] = updated
        counts[path] = counts.get(path, 0) + count

    changelog = root / "CHANGELOG.md"
    if changelog.is_file():
        text = edits.get(changelog) or changelog.read_text(encoding="utf-8")
        updated, detail = update_changelog(text, new, release_date, notes)
        edits[changelog] = updated
        changes["CHANGELOG.md"] = detail
    else:
        errors.append("CHANGELOG.md: missing")

    if errors:
        raise ReleaseError("refusing to bump:\n  " + "\n  ".join(errors))

    for path, count in counts.items():
        changes[path] = f"{count} reference{'s' if count != 1 else ''} {current} -> {new}"
    for file, text in edits.items():
        file.write_text(text, encoding="utf-8")

    print(f"release version {current} -> {new} ({release_date})")
    for path in (
        "pyproject.toml",
        "CITATION.cff",
        "CHANGELOG.md",
        "uv.lock",
        "src/tokenizer_lab/__init__.py",
        "README.md",
        "docs/RELEASE.md",
    ):
        print(f"  {path}: {changes[path]}")
    if not notes:
        print("  warning: no --note given; CHANGELOG.md still holds the pending-notes placeholder", file=sys.stderr)
    print("next: review the diff, run `make release-check` (or `make check`), then commit; tagging is a human step.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", nargs="?", help="next semantic version, for example 0.3.0")
    parser.add_argument("--check", action="store_true", help="fail when any location disagrees with pyproject.toml")
    parser.add_argument("--note", action="append", default=[], metavar="TEXT", help="CHANGELOG bullet (repeatable)")
    parser.add_argument("--date", default=date.today().isoformat(), help="release date for the changelog (YYYY-MM-DD)")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root (defaults to this checkout)")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if args.check:
        if args.version:
            parser.error("--check does not take a version")
        return check(root)
    if not args.version:
        parser.error("give the next version, or use --check")
    try:
        date.fromisoformat(args.date)
    except ValueError:
        parser.error(f"--date must be YYYY-MM-DD, got {args.date!r}")
    try:
        return bump(root, args.version, args.note, args.date)
    except ReleaseError as error:
        print(f"release bump failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
