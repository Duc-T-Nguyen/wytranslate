# wytranslate

Self-hosted, open-source Python CLI that takes an article URL and/or a local `.mp4` video and outputs a translated Markdown article and translated `.srt` subtitle file.

## Prerequisites

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` (for video audio extraction):
  ```bash
  brew install ffmpeg
  ```
- [Ollama](https://ollama.com/) (for local LLM translation):
  ```bash
  brew install ollama
  ollama pull qwen2.5:7b
  ```

## Usage

```bash
uv run wytranslate --help

uv run wytranslate \
  --url "https://example.com/article" \
  --video ./clip.mp4 \
  --target-lang vi \
  --out ./output
```

## Development

```bash
uv run pytest
```
