"""Core translation pipeline shared by the CLI and Gradio UI."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import srt

from wytranslate.article import fetch_article, format_article_markdown, translate_article
from wytranslate.io_utils import slugify, write_markdown, write_srt
from wytranslate.translate import Translator
from wytranslate.video import extract_audio, transcribe_audio, translate_subtitles

StageName = Literal[
    "fetching_article",
    "translating_article",
    "extracting_audio",
    "transcribing",
    "translating_subtitles",
]


@dataclass(slots=True)
class ProgressEvent:
    """Structured progress update emitted by the pipeline."""

    stage: StageName
    status: Literal["started", "completed"]
    message: str
    fraction: float | None = None


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass(slots=True)
class PipelineConfig:
    """Inputs and options for a single translation pipeline run."""

    url: str | None = None
    video: Path | None = None
    target_lang: str = "en"
    out_dir: Path = Path("output")
    whisper_model: str = "mlx-community/whisper-small-mlx"
    keep_source: bool = False


@dataclass(slots=True)
class OutputFile:
    """A single generated artifact written to disk."""

    label: str
    path: Path


@dataclass(slots=True)
class PipelineResult:
    """Paths and in-memory text produced by a pipeline run."""

    written_files: list[OutputFile] = field(default_factory=list)
    source_markdown: str | None = None
    translated_markdown: str | None = None
    source_srt: str | None = None
    translated_srt: str | None = None
    article_md_path: Path | None = None
    subtitle_srt_path: Path | None = None


def run_pipeline(
    config: PipelineConfig,
    translator: Translator,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Execute the article and/or video translation pipeline and write outputs."""
    if not config.url and not config.video:
        raise ValueError("Provide at least one of url or video.")
    if config.video is not None and not config.video.exists():
        raise FileNotFoundError(f"Video file not found: {config.video}")

    config.out_dir.mkdir(parents=True, exist_ok=True)
    lang_slug = slugify(config.target_lang, fallback="out")
    result = PipelineResult()

    total_steps = (2 if config.url else 0) + (3 if config.video is not None else 0)
    completed_steps = 0

    def emit(stage: StageName, status: Literal["started", "completed"], message: str) -> None:
        nonlocal completed_steps
        if status == "completed":
            completed_steps += 1
        if on_progress is not None:
            fraction = completed_steps / total_steps if total_steps > 0 else 1.0
            on_progress(ProgressEvent(stage=stage, status=status, message=message, fraction=fraction))

    if config.url:
        emit("fetching_article", "started", "Fetching article...")
        article = fetch_article(config.url)
        emit("fetching_article", "completed", "Fetching article")

        emit("translating_article", "started", f"Translating article to {config.target_lang}...")
        translated_article = translate_article(article, translator, config.target_lang)
        emit("translating_article", "completed", f"Translating article ({config.target_lang})")

        source_md_text = format_article_markdown(article)
        translated_md_text = format_article_markdown(translated_article)
        result.source_markdown = source_md_text
        result.translated_markdown = translated_md_text

        article_slug = slugify(article.title, fallback="") or slugify(
            translated_article.title, fallback="article"
        )

        if config.keep_source:
            src_md = write_markdown(config.out_dir / f"{article_slug}.source.md", source_md_text)
            result.written_files.append(OutputFile("Source Markdown", src_md))

        out_md = write_markdown(config.out_dir / f"{article_slug}.{lang_slug}.md", translated_md_text)
        result.article_md_path = out_md
        result.written_files.append(OutputFile("Translated Markdown", out_md))

    if config.video is not None:
        with tempfile.TemporaryDirectory(prefix="wytranslate_") as tmpdir:
            wav_path = Path(tmpdir) / f"{config.video.stem}.wav"
            emit("extracting_audio", "started", "Extracting audio...")
            extract_audio(config.video, wav_path)
            emit("extracting_audio", "completed", "Extracting audio")

            emit("transcribing", "started", "Transcribing...")
            source_subtitles = transcribe_audio(wav_path, whisper_model=config.whisper_model)
            emit("transcribing", "completed", f"Transcribing ({len(source_subtitles)} cues)")

        result.source_srt = srt.compose(source_subtitles)
        if config.keep_source:
            src_srt = write_srt(config.out_dir / f"{config.video.stem}.source.srt", source_subtitles)
            result.written_files.append(OutputFile("Source Subtitles", src_srt))

        emit(
            "translating_subtitles",
            "started",
            f"Translating subtitles ({len(source_subtitles)} cues) to {config.target_lang}...",
        )
        translated_subtitles = translate_subtitles(source_subtitles, translator, config.target_lang)
        emit("translating_subtitles", "completed", f"Translating subtitles ({config.target_lang})")

        result.translated_srt = srt.compose(translated_subtitles)
        out_srt = write_srt(config.out_dir / f"{config.video.stem}.{lang_slug}.srt", translated_subtitles)
        result.subtitle_srt_path = out_srt
        result.written_files.append(OutputFile("Translated Subtitles", out_srt))

    return result
