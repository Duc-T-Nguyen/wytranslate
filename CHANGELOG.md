# Changelog

All notable changes to `wytranslate` will be documented in this file.

## [Unreleased]

### Added
- Hardened `.gitignore` for caches, audio/video media, uploads, and local `.env*` files.
- Added `.pre-commit-config.yaml` with `ruff` and a guard hook blocking accidental commits of `output/`, media files, and `.env*`.
- Added `ruff` linter/formatter configuration to `pyproject.toml`.
- Expanded `README.md` with full CLI reference, architecture overview, and development commands.

## [0.1.0] - 2026-12-29

### Added
- Initial `wytranslate` Python package and Typer CLI (`--url`, `--video`, `--target-lang`, `--out`, `--model`, `--ollama-url`, `--whisper-model`, `--keep-source`, `--dry-run`).
- `OllamaTranslator` with 2x HTTP retry logic, `/api/tags` health check, Markdown-preserving prompts, and indexed JSON subtitle translation with per-cue fallback.
- `trafilatura` article extraction with metadata (`title`, `author`, `date`), heading/paragraph chunking (1,500–2,500 chars), and fenced code-block placeholder protection.
- `ffmpeg` 16 kHz mono WAV extraction, `mlx-whisper` transcription, and timestamp-preserving SRT subtitle translation with 2-line readability wrapping.
- Rich progress spinners, preflight checks (`ffmpeg` + Ollama), and 29 pytest unit/end-to-end tests.
