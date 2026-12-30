"""Filesystem and output formatting utilities."""

from __future__ import annotations

import re
from pathlib import Path

import srt


def slugify(text: str, fallback: str = "article") -> str:
    """Convert a title or string into a filesystem-safe lowercase slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or fallback


def write_markdown(path: Path, content: str) -> Path:
    """Write UTF-8 Markdown content to disk, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def write_srt(path: Path, subtitles: list[srt.Subtitle]) -> Path:
    """Serialize and write SRT subtitles to disk as UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(srt.compose(subtitles), encoding="utf-8")
    return path
