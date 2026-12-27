"""Tests for dataset README discovery, loading, and fingerprint folding."""

from __future__ import annotations

from pathlib import Path

import pytest

from governor_ds_tools.loading import content_fingerprint
from governor_ds_tools.settings import LaunchSettings
from governor_ds_tools.readme import (
    discover_readme,
    discover_readme_bytes,
    read_readme_text,
)


def test_discover_readme_md_in_dir(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# hello")
    assert discover_readme(tmp_path) == tmp_path / "README.md"


def test_discover_readme_txt_in_dir(tmp_path: Path) -> None:
    (tmp_path / "readme.txt").write_text("plain text")
    assert discover_readme(tmp_path) == tmp_path / "readme.txt"


def test_discover_readme_case_insensitive(tmp_path: Path) -> None:
    path = tmp_path / "ReadMe.MD"
    path.write_text("mixed case")
    assert discover_readme(tmp_path) == path


def test_discover_readme_sibling_of_file(tmp_path: Path) -> None:
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n")
    readme = tmp_path / "README.md"
    readme.write_text("about")
    assert discover_readme(csv) == readme


def test_discover_readme_absent(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    assert discover_readme(tmp_path) is None


def test_discover_readme_missing_dir(tmp_path: Path) -> None:
    assert discover_readme(tmp_path / "does_not_exist") is None


def test_discover_readme_deterministic_pick(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("md")
    (tmp_path / "readme.txt").write_text("txt")
    chosen = discover_readme(tmp_path)
    # Sorted pick: README.md < readme.txt ascii-wise ('R' 0x52 < 'r' 0x72)
    assert chosen == tmp_path / "README.md"


def test_discover_readme_ignores_other_files(tmp_path: Path) -> None:
    (tmp_path / "readme.rst").write_text("wrong ext")
    (tmp_path / "notes.md").write_text("wrong stem")
    assert discover_readme(tmp_path) is None


def test_read_readme_text_under_cap(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("short")
    assert read_readme_text(readme) == "short"


def test_read_readme_text_truncates_over_cap(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("x" * 100_000)
    text = read_readme_text(readme)
    assert "truncated" in text
    assert len(text) < 100_000


def test_discover_readme_bytes_absent(tmp_path: Path) -> None:
    assert discover_readme_bytes(tmp_path) is None


def test_fingerprint_changes_with_readme_content(tmp_path: Path) -> None:
    (tmp_path / "train.csv").write_text("a,b\n1,2\n")
    no_readme = _fingerprint(tmp_path)

    (tmp_path / "README.md").write_text("problem statement v1")
    v1 = _fingerprint(tmp_path)

    (tmp_path / "README.md").write_text("problem statement v2 — edited")
    v2 = _fingerprint(tmp_path)

    assert no_readme != v1
    assert v1 != v2


def test_fingerprint_stable_without_readme(tmp_path: Path) -> None:
    (tmp_path / "train.csv").write_text("a,b\n1,2\n")
    assert _fingerprint(tmp_path) == _fingerprint(tmp_path)


@pytest.mark.parametrize("name", ["README.MD", "readme.md", "Readme.Txt", "README.txt"])
def test_discover_readme_various_cases(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text("c")
    assert discover_readme(tmp_path) == path


def _fingerprint(path: Path) -> str:
    # GOVERNOR's CSVFingerprinter() ignored no files.
    return content_fingerprint(LaunchSettings(data_path=path, ignore_files=frozenset()))
