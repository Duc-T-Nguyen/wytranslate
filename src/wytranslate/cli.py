"""CLI entry point for wytranslate."""

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

from wytranslate import __version__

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
        Optional[str],
        typer.Option("--url", "-u", help="Article URL to fetch and translate to Markdown."),
    ] = None,
    video: Annotated[
        Optional[Path],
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
    keep_source: Annotated[
        bool,
        typer.Option("--keep-source", help="Also save untranslated source .md and .srt files."),
    ] = False,
    version: Annotated[
        Optional[bool],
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

    console.print(Panel("\n".join(summary_lines), title="wytranslate plan", border_style="cyan"))
    console.print("[yellow]Pipeline modules are scaffolded and ready for implementation.[/yellow]")
