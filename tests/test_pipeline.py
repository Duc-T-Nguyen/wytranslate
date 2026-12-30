"""Smoke tests for wytranslate CLI and I/O utilities."""

from datetime import timedelta
from pathlib import Path

import srt
from typer.testing import CliRunner

from wytranslate.cli import app
from wytranslate.io_utils import slugify, write_markdown, write_srt

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "--url" in result.stdout
    assert "--video" in result.stdout
    assert "--target-lang" in result.stdout


def test_cli_requires_url_or_video() -> None:
    result = runner.invoke(app, ["--target-lang", "vi"])
    assert result.exit_code == 1
    assert "Provide at least one of --url or --video" in result.stdout


def test_cli_plan_with_url(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["--url", "https://example.com/post", "--target-lang", "vi", "--out", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert "wytranslate plan" in result.stdout


def test_slugify() -> None:
    assert slugify("Hello, World! 2026") == "hello-world-2026"
    assert slugify("   ", fallback="untitled") == "untitled"


def test_write_markdown_and_srt(tmp_path: Path) -> None:
    md_file = write_markdown(tmp_path / "post.md", "# Title\n\nBody")
    assert md_file.read_text(encoding="utf-8") == "# Title\n\nBody"

    cues = [
        srt.Subtitle(
            index=1,
            start=timedelta(seconds=0),
            end=timedelta(seconds=2),
            content="Hello world",
        )
    ]
    srt_file = write_srt(tmp_path / "clip.srt", cues)
    parsed = list(srt.parse(srt_file.read_text(encoding="utf-8")))
    assert len(parsed) == 1
    assert parsed[0].content == "Hello world"
