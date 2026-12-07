"""Release tooling: one version source, bump everywhere, fail on drift."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("release_bump", ROOT / "tools/release/bump.py")
assert SPEC and SPEC.loader
bump = importlib.util.module_from_spec(SPEC)
sys.modules["release_bump"] = bump
SPEC.loader.exec_module(bump)

OLD = "1.2.3"
NEW = "1.3.0"
DATE = "2026-12-07"


def write_repository(root: Path) -> None:
    files = {
        "pyproject.toml": '[project]\nname = "fixture-lab"\nversion = "1.2.3"\ndependencies = []\n',
        "CITATION.cff": "cff-version: 1.2.0\nversion: 1.2.3\n",
        "CHANGELOG.md": "# Changelog\n\n## 1.2.3 — 2026-01-01\n\n- Initial.\n",
        "uv.lock": (
            'version = 1\n\n[[package]]\nname = "anyio"\nversion = "4.0.0"\n\n'
            '[[package]]\nname = "fixture-lab"\nversion = "1.2.3"\nsource = { editable = "." }\n'
        ),
        "src/tokenizer_lab/__init__.py": '__version__ = "1.2.3"\n',
        "README.md": (
            "**Release 1.2.3 · 1 profile · 2 observations.**\n\n"
            "1. Download the **1.2.3 starter ZIP** for your computer.\n\n"
            "The application version **1.2.3** is current.\n"
        ),
        "docs/RELEASE.md": (
            "# Prepare and publish release 1.2.3\n\nApplication **1.2.3** uses `tokenizer-lab-1.2.3-source.tar.gz`.\n"
        ),
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def read(root: Path, name: str) -> str:
    return (root / name).read_text(encoding="utf-8")


def test_check_passes_when_every_location_agrees(tmp_path, capsys):
    write_repository(tmp_path)

    assert bump.check(tmp_path) == 0

    assert "agree at 1.2.3" in capsys.readouterr().out


def test_bump_updates_every_location_and_the_changelog(tmp_path):
    write_repository(tmp_path)

    assert bump.bump(tmp_path, NEW, ["Added a profile."], DATE) == 0

    assert 'version = "1.3.0"' in read(tmp_path, "pyproject.toml")
    assert "version: 1.3.0" in read(tmp_path, "CITATION.cff")
    assert '__version__ = "1.3.0"' in read(tmp_path, "src/tokenizer_lab/__init__.py")
    # The editable project package moves; dependency versions do not.
    assert 'name = "fixture-lab"\nversion = "1.3.0"' in read(tmp_path, "uv.lock")
    assert 'name = "anyio"\nversion = "4.0.0"' in read(tmp_path, "uv.lock")
    assert "**Release 1.3.0 ·" in read(tmp_path, "README.md")
    assert "The application version **1.3.0** is current." in read(tmp_path, "README.md")
    release = read(tmp_path, "docs/RELEASE.md")
    assert "# Prepare and publish release 1.3.0" in release
    assert "Application **1.3.0**" in release
    assert "tokenizer-lab-1.3.0-source.tar.gz" in release

    changelog = read(tmp_path, "CHANGELOG.md")
    assert changelog.splitlines()[2] == f"## {NEW} — {DATE}"
    assert "- Added a profile." in changelog
    assert changelog.index(f"## {NEW}") < changelog.index(f"## {OLD}")
    assert bump.check(tmp_path) == 0


def test_bump_leaves_a_pending_marker_without_notes(tmp_path, capsys):
    write_repository(tmp_path)

    assert bump.bump(tmp_path, NEW, [], DATE) == 0

    assert bump.PENDING_NOTE in read(tmp_path, "CHANGELOG.md")
    assert "no --note given" in capsys.readouterr().err


def test_bump_promotes_an_unreleased_changelog_section(tmp_path):
    write_repository(tmp_path)
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## Unreleased\n\n- Reworked the launcher.\n", encoding="utf-8"
    )

    assert bump.bump(tmp_path, NEW, [], DATE) == 0

    changelog = read(tmp_path, "CHANGELOG.md")
    assert f"## {NEW} — {DATE}" in changelog
    assert "Unreleased" not in changelog
    assert "- Reworked the launcher." in changelog


def test_check_reports_the_file_and_line_of_drift(tmp_path, capsys):
    write_repository(tmp_path)
    citation = tmp_path / "CITATION.cff"
    citation.write_text(
        citation.read_text(encoding="utf-8").replace("version: 1.2.3", "version: 1.2.2"), encoding="utf-8"
    )

    assert bump.check(tmp_path) == 1

    err = capsys.readouterr().err
    assert "release version drift" in err
    assert "CITATION.cff:2" in err
    assert "1.2.2" in err
    assert "expected 1.2.3" in err


@pytest.mark.parametrize("new", ["1.2.2", "1.2.3", "1.3", "1.3.0.0", "v1.3.0"])
def test_bump_rejects_invalid_or_non_increasing_versions(tmp_path, new):
    write_repository(tmp_path)

    with pytest.raises(bump.ReleaseError):
        bump.bump(tmp_path, new, [], DATE)


def test_bump_is_all_or_nothing_when_a_location_is_missing(tmp_path):
    write_repository(tmp_path)
    (tmp_path / "docs/RELEASE.md").unlink()

    with pytest.raises(bump.ReleaseError):
        bump.bump(tmp_path, NEW, [], DATE)

    assert f'version = "{OLD}"' in read(tmp_path, "pyproject.toml")
    assert f"version: {OLD}" in read(tmp_path, "CITATION.cff")
