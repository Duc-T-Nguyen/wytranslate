"""CLI entry point for wytranslate."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TaskID, TextColumn, TimeElapsedColumn
from rich.table import Table

from wytranslate import __version__
from wytranslate.pipeline import PipelineConfig, ProgressEvent, run_pipeline
from wytranslate.translate import TranslationConfig, create_translator, load_glossary
from wytranslate.video import check_ffmpeg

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
    engine: Annotated[
        Literal["ollama", "openai-compat"],
        typer.Option("--engine", "-e", help="Translation backend: 'ollama' or 'openai-compat'."),
    ] = "ollama",
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Local model name for translation."),
    ] = "qwen2.5:7b",
    ollama_url: Annotated[
        str,
        typer.Option("--ollama-url", "--base-url", help="Base URL for the local translation server."),
    ] = "http://localhost:11434",
    whisper_model: Annotated[
        str,
        typer.Option("--whisper-model", help="Hugging Face repo or local path for mlx-whisper."),
    ] = "mlx-community/whisper-small-mlx",
    glossary: Annotated[
        Path | None,
        typer.Option(
            "--glossary",
            "-g",
            help="Optional JSON file mapping source terms to fixed target translations.",
        ),
    ] = None,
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

    glossary_map: dict[str, str] | None = None
    if glossary is not None:
        try:
            glossary_map = load_glossary(glossary)
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    out.mkdir(parents=True, exist_ok=True)

    summary_lines = [
        f"[bold]Target language:[/bold] {target_lang}",
        f"[bold]Output dir:[/bold] {out.resolve()}",
        f"[bold]Translator:[/bold] {engine} ({model} @ {ollama_url})",
        f"[bold]Keep source:[/bold] {keep_source}",
    ]
    if url:
        summary_lines.append(f"[bold]Article URL:[/bold] {url}")
    if video:
        summary_lines.append(f"[bold]Video file:[/bold] {video}")
        summary_lines.append(f"[bold]Whisper model:[/bold] {whisper_model}")
    if glossary_map:
        summary_lines.append(f"[bold]Glossary terms:[/bold] {len(glossary_map)} ({glossary})")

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

    translator = create_translator(
        TranslationConfig(
            engine=engine,
            model=model,
            base_url=ollama_url,
            api_key=os.environ.get("WYTRANSLATE_API_KEY"),
            glossary=glossary_map,
        )
    )
    if hasattr(translator, "check_health_detail"):
        health = translator.check_health_detail()
        if not health.ok:
            console.print(f"[red]Error:[/red] {health.message}")
            raise typer.Exit(code=1)
    elif not translator.check_health():
        console.print(
            f"[red]Error:[/red] Could not reach {engine} at {ollama_url}. "
            f"Ensure the server is running and '{model}' is available."
        )
        raise typer.Exit(code=1)

    config = PipelineConfig(
        url=url,
        video=video,
        target_lang=target_lang,
        out_dir=out,
        whisper_model=whisper_model,
        keep_source=keep_source,
    )

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            task_ids: dict[str, TaskID] = {}

            def handle_progress(event: ProgressEvent) -> None:
                if event.status == "started":
                    task_ids[event.stage] = progress.add_task(
                        f"[bold cyan]{event.message}[/bold cyan]",
                        total=1,
                    )
                elif event.stage in task_ids:
                    progress.update(
                        task_ids[event.stage],
                        completed=1,
                        description=f"[green]✓ {event.message}[/green]",
                    )

            result = run_pipeline(config, translator, on_progress=handle_progress)
    except Exception as exc:
        console.print(f"[red]Pipeline failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Generated Outputs", show_lines=False)
    table.add_column("Type", style="bold green")
    table.add_column("Path", style="white")
    for item in result.written_files:
        table.add_row(item.label, str(item.path))
    console.print(table)
