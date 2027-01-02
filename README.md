# wytranslate

Self-hosted, 100% open-source Python CLI that takes a web article URL and/or a local `.mp4` video and outputs a translated Markdown article and translated `.srt` subtitle file—powered locally by **Ollama** (or any **OpenAI-compatible** local server), **`trafilatura`**, **`ffmpeg`**, and **`mlx-whisper`**.

## Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- **`ffmpeg`** (required only when translating `.mp4` videos):
  ```bash
  brew install ffmpeg
  ```
- **[Ollama](https://ollama.com/)** with a local translation model pulled:
  ```bash
  brew install ollama
  ollama serve
  ollama pull qwen2.5:7b
  ```

## Usage

You can pass `--url`, `--video`, or both together:

```bash
# Show all CLI options
uv run wytranslate --help

# Translate both an article URL and a local MP4 video
uv run wytranslate \
  --url "https://example.com/article" \
  --video ./clip.mp4 \
  --target-lang vi \
  --out ./output \
  --keep-source

# Translate an article URL with a custom terminology glossary
uv run wytranslate \
  --url "https://example.com/article" \
  --target-lang en \
  --glossary ./glossary.json \
  --out ./output

# Use a self-hosted OpenAI-compatible server (LM Studio, llama.cpp server, vLLM)
uv run wytranslate \
  --url "https://example.com/article" \
  --engine openai-compat \
  --base-url "http://localhost:1234/v1" \
  --model "qwen2.5-7b-instruct" \
  --target-lang en

# Preview the execution plan without running translation
uv run wytranslate --url "https://example.com/article" --target-lang vi --dry-run
```

> **macOS note:** If your project lives under `~/Documents` (iCloud-synced), Python 3.12 can ignore hidden editable `.pth` files. Run `uv run --no-editable wytranslate ...` if you ever hit `ModuleNotFoundError: No module named 'wytranslate'`.

### Key CLI Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--url`, `-u` | `None` | Article URL to fetch and translate to Markdown |
| `--video`, `-v` | `None` | Local `.mp4` file to transcribe and translate to `.srt` |
| `--target-lang`, `-l` | `en` | Target language code or name (`en`, `vi`, `es`, `French`, …) |
| `--out`, `-o` | `output` | Output directory (git-ignored) |
| `--engine`, `-e` | `ollama` | Backend engine: `ollama` or `openai-compat` |
| `--model`, `-m` | `qwen2.5:7b` | Local model name |
| `--ollama-url`, `--base-url` | `http://localhost:11434` | Local translation server base URL |
| `--whisper-model` | `mlx-community/whisper-small-mlx` | Hugging Face repo or local path for `mlx-whisper` |
| `--glossary`, `-g` | `None` | Optional JSON file mapping source terms to fixed translations |
| `--keep-source` | `False` | Also save untranslated `.source.md` / `.source.srt` files |
| `--dry-run` | `False` | Validate inputs, create `--out`, and print plan without running |

### Glossary Format (`glossary.json`)

Provide a flat JSON object mapping source terms to their required target translations. Glossary terms are injected into both Markdown and subtitle prompts, and the last 1–2 translated sentences are carried forward across chunks/batches for consistent tone and terminology:

```json
{
  "现代化产业体系": "modern industrial system",
  "高质量发展": "high-quality development"
}
```

### Security & Secrets

- Never commit `.env*`, `*.key`, `*.pem`, `secrets.*`, `output/`, `uploads/`, or media files (`*.mp4`, `*.srt`, `*.wav`, `*.mp3`). Both `.gitignore` and `.pre-commit-config.yaml` block these automatically.
- If your local OpenAI-compatible server requires a bearer token, export it in your shell rather than writing it to tracked files:
  ```bash
  export WYTRANSLATE_API_KEY="your-local-token"
  ```

## Project Architecture

```text
src/wytranslate/
├── cli.py        # Typer CLI, preflight checks, Rich progress spinners & summary table
├── pipeline.py   # Shared PipelineConfig, PipelineResult, and run_pipeline() with progress events
├── article.py    # trafilatura extraction + metadata, heading/paragraph chunking, code-block protection
├── video.py      # ffmpeg 16 kHz mono WAV extraction, mlx-whisper transcription, batched SRT translation
├── translate.py  # TranslationConfig, create_translator() factory, Ollama & OpenAI-compat backends, glossary/context
└── io_utils.py   # Slugify and UTF-8 Markdown / SRT writers
```

## Development

```bash
# Run test suite
uv run pytest -v

# Lint and format
uv run ruff check .
uv run ruff format --check .
```
