# Changelog

All notable changes to `wytranslate` will be documented in this file.

## [Unreleased]

### Added
- Shared `pipeline.py` service layer (`PipelineConfig`, `PipelineResult`, `ProgressEvent`, `run_pipeline`) decoupling core orchestration from `cli.py`.
- `TranslationConfig`, `HealthStatus`, `create_translator()` factory, and `OpenAICompatTranslator` backend (`--engine openai-compat`, `--base-url`, `WYTRANSLATE_API_KEY` env var).
- Ollama model presence verification in `check_health_detail()` and `list_models()` with actionable `ollama pull <model>` hints.
- Terminology glossary support (`--glossary glossary.json`, `load_glossary()`) injected into Markdown and subtitle prompts.
- Cross-chunk and cross-batch read-only context continuity for consistent terminology and tone across long articles and videos.
- Hardened `.gitignore` and `.pre-commit-config.yaml` to block `output/`, `uploads/`, `tmp/`, media files, `.env*`, `*.key`, `*.pem`, and `secrets.*`.
- Updated `README.md` with glossary format, backend options, security guidance, and architecture overview.

## [0.1.0] - 2026-12-29

### Added
- Initial `wytranslate` Python package and Typer CLI (`--url`, `--video`, `--target-lang`, `--out`, `--model`, `--ollama-url`, `--whisper-model`, `--keep-source`, `--dry-run`).
- `OllamaTranslator` with 2x HTTP retry logic, `/api/tags` health check, Markdown-preserving prompts, and indexed JSON subtitle translation with per-cue fallback.
- `trafilatura` article extraction with metadata (`title`, `author`, `date`), heading/paragraph chunking (1,500–2,500 chars), and fenced code-block placeholder protection.
- `ffmpeg` 16 kHz mono WAV extraction, `mlx-whisper` transcription, and timestamp-preserving SRT subtitle translation with 2-line readability wrapping.
- Rich progress spinners, preflight checks (`ffmpeg` + Ollama), and pytest unit/end-to-end tests.
