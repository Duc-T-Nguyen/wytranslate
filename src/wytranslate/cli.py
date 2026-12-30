"""CLI entry point for wytranslate."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from wytranslate import __version__
from wytranslate.article import fetch_article, format_article_markdown, translate_article
from wytranslate.io_utils import slugify, write_markdown, write_srt
from wytranslate.translate import OllamaTranslator
from wytranslate.video import check_ffmpeg, extract_audio, transcribe_audio, translate_subtitles

app = typer.Typer(
    name="wytranslate",
    help="Self-hosted CLI that translates a web article to Markdown and a local MP4 to SRT subtitles.",
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"wytranslate {__version__}")
        raise typer.Exit()


@app.command()
def run(
    url: Annotated[
        str | None,
        typer.Option("--url", "-u", help="Article URL to fetch and translate to Markdown."),
    ] = None,
    video: Annotated[
        Path | None,
        typer.Option("--video", "-v", help="Path to a local MP4 file to transcribe and translate to SRT."),
    ] = None,
    target_lang: Annotated[
        str,
        typer.Option("--target-lang", "-l", help="Target language code or name (e.g. 'vi', 'es', 'French')."),
    ] = "en",
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output directory for translated files."),
    ] = Path("output"),
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Local Ollama model name for translation."),
    ] = "qwen2.5:7b",
    ollama_url: Annotated[
        str,
        typer.Option("--ollama-url", help="Base URL for the local Ollama server."),
    ] = "http://localhost:11434",
    whisper_model: Annotated[
        str,
        typer.Option("--whisper-model", help="Hugging Face repo or local path for mlx-whisper."),
    ] = "mlx-community/whisper-small-mlx",
    keep_source: Annotated[
        bool,
        typer.Option("--keep-source", help="Also save untranslated source .md and .srt files."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate inputs, create output directory, and print plan without running.",
        ),
    ] = False,
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version and exit."),
    ] = None,
) -> None:
    """Translate an article URL and/or a local MP4 video into target-language outputs."""
    if not url and not video:
        console.print("[red]Error:[/red] Provide at least one of --url or --video.")
        raise typer.Exit(code=1)

    if video is not None and not video.exists():
        console.print(f"[red]Error:[/red] Video file not found: {video}")
        raise typer.Exit(code=1)

    out.mkdir(parents=True, exist_ok=True)
    lang_slug = slugify(target_lang, fallback="out")

    summary_lines = [
        f"[bold]Target language:[/bold] {target_lang}",
        f"[bold]Output dir:[/bold] {out.resolve()}",
        f"[bold]Translator:[/bold] Ollama ({model} @ {ollama_url})",
        f"[bold]Keep source:[/bold] {keep_source}",
    ]
    if url:
        summary_lines.append(f"[bold]Article URL:[/bold] {url}")
    if video:
        summary_lines.append(f"[bold]Video file:[/bold] {video}")
        summary_lines.append(f"[bold]Whisper model:[/bold] {whisper_model}")

    console.print(Panel("\n".join(summary_lines), title="wytranslate plan", border_style="cyan"))

    if dry_run:
        console.print("[yellow]Dry run enabled — skipping execution.[/yellow]")
        return

    # Preflight checks before doing heavy work.
    if video is not None and not check_ffmpeg():
        console.print(
            "[red]Error:[/red] ffmpeg is not installed or not on PATH. "
            "Install it with [bold]brew install ffmpeg[/bold]."
        )
        raise typer.Exit(code=1)

    translator = OllamaTranslator(model=model, base_url=ollama_url)
    if not translator.check_health():
        console.print(
            f"[red]Error:[/red] Could not reach Ollama at {ollama_url}. "
            "Start Ollama and ensure your model is pulled (e.g. [bold]ollama pull qwen2.5:7b[/bold])."
        )
        raise typer.Exit(code=1)

    written_files: list[tuple[str, Path]] = []

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            if url:
                fetch_task = progress.add_task("[bold cyan]Fetching article...[/bold cyan]", total=1)
                article = fetch_article(url)
                progress.update(fetch_task, completed=1, description="[green]✓ Fetching article[/green]")

                translate_art_task = progress.add_task(
                    f"[bold cyan]Translating article to {target_lang}...[/bold cyan]", total=1
                )
                translated_article = translate_article(article, translator, target_lang)
                progress.update(
                    translate_art_task,
                    completed=1,
                    description=f"[green]✓ Translating article ({target_lang})[/green]",
                )

                # Prefer an ASCII slug from the source title; if non-ASCII, use the translated title.
                article_slug = slugify(article.title, fallback="") or slugify(
                    translated_article.title, fallback="article"
                )

                if keep_source:
                    src_md = write_markdown(
                        out / f"{article_slug}.source.md",
                        format_article_markdown(article),
                    )
                    written_files.append(("Source Markdown", src_md))

                out_md = write_markdown(
                    out / f"{article_slug}.{lang_slug}.md",
                    format_article_markdown(translated_article),
                )
                written_files.append(("Translated Markdown", out_md))

            if video is not None:
                with tempfile.TemporaryDirectory(prefix="wytranslate_") as tmpdir:
                    wav_path = Path(tmpdir) / f"{video.stem}.wav"
                    extract_task = progress.add_task("[bold cyan]Extracting audio...[/bold cyan]", total=1)
                    extract_audio(video, wav_path)
                    progress.update(
                        extract_task,
                        completed=1,
                        description="[green]✓ Extracting audio[/green]",
                    )

                    transcribe_task = progress.add_task("[bold cyan]Transcribing...[/bold cyan]", total=1)
                    source_subtitles = transcribe_audio(wav_path, whisper_model=whisper_model)
                    progress.update(
                        transcribe_task,
                        completed=1,
                        description=f"[green]✓ Transcribing ({len(source_subtitles)} cues)[/green]",
                    )

                if keep_source:
                    src_srt = write_srt(out / f"{video.stem}.source.srt", source_subtitles)
                    written_files.append(("Source Subtitles", src_srt))

                translate_srt_task = progress.add_task(
                    f"[bold cyan]Translating subtitles ({len(source_subtitles)} cues) "
                    f"to {target_lang}...[/bold cyan]",
                    total=1,
                )
                translated_subtitles = translate_subtitles(source_subtitles, translator, target_lang)
                progress.update(
                    translate_srt_task,
                    completed=1,
                    description=f"[green]✓ Translating subtitles ({target_lang})[/green]",
                )

                out_srt = write_srt(out / f"{video.stem}.{lang_slug}.srt", translated_subtitles)
                written_files.append(("Translated Subtitles", out_srt))
    except Exception as exc:
        console.print(f"[red]Pipeline failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Generated Outputs", show_lines=False)
    table.add_column("Type", style="bold green")
    table.add_column("Path", style="white")
    for label, path in written_files:
        table.add_row(label, str(path))
    console.print(table)
