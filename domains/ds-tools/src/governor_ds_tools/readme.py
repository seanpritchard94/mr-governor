"""Dataset README discovery and loading.

The user can place a ``README.md`` or ``README.txt`` next to (or inside) the
dataset to provide data-dictionary content and problem-statement guidance
to the LLM. Discovery is case-insensitive on both stem and extension so
``ReadMe.MD``, ``readme.txt``, and ``README.md`` all resolve.
"""

from __future__ import annotations

from pathlib import Path

# Hard cap on README bytes read into memory. Large READMEs would bloat every
# phase's prompt; 32KB comfortably holds a detailed data dictionary plus
# problem statement without dominating the context window.
_MAX_README_BYTES = 32 * 1024

_README_STEM = "readme"
_README_SUFFIXES = (".md", ".txt")


def discover_readme(data_path: str | Path) -> Path | None:
    """Return the path of a README sibling (or child, if *data_path* is a dir).

    Discovery is case-insensitive. When multiple candidates exist, returns
    the first in sorted order for determinism. Returns ``None`` if none
    exist or the directory is missing — callers should treat absence as a
    normal, non-error condition.
    """
    p = Path(data_path)
    search_dir = p if p.is_dir() else p.parent
    if not search_dir.is_dir():
        return None

    matches: list[Path] = []
    for entry in search_dir.iterdir():
        if not entry.is_file():
            continue
        if entry.stem.lower() != _README_STEM:
            continue
        if entry.suffix.lower() not in _README_SUFFIXES:
            continue
        matches.append(entry)

    if not matches:
        return None
    return sorted(matches)[0]


def read_readme_text(path: Path) -> str:
    """Read the README at *path*, capped at ``_MAX_README_BYTES``.

    Truncation appends a visible marker so the LLM can tell content was
    cut. Bytes are decoded as UTF-8 with replacement so a stray non-UTF-8
    character doesn't break the whole workflow.
    """
    data = path.read_bytes()
    truncated = False
    if len(data) > _MAX_README_BYTES:
        data = data[:_MAX_README_BYTES]
        truncated = True
    text = data.decode("utf-8", errors="replace")
    if truncated:
        text += "\n\n[… README truncated for prompt size]"
    return text


def discover_readme_bytes(data_path: str | Path) -> bytes | None:
    """Return the raw bytes of a discovered README, capped, or ``None``.

    Used by the fingerprinter so that edits to guidance invalidate
    prior checkpoints. The cap matches :func:`read_readme_text` so the
    fingerprint stays consistent with what the LLM actually sees.
    """
    path = discover_readme(data_path)
    if path is None:
        return None
    data = path.read_bytes()
    if len(data) > _MAX_README_BYTES:
        data = data[:_MAX_README_BYTES]
    return data
