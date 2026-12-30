"""Translation engine interfaces and local Ollama client."""

from __future__ import annotations

from typing import Protocol

import httpx


class Translator(Protocol):
    """Protocol for pluggable self-hosted translation backends."""

    def translate_markdown(self, text: str, target_lang: str) -> str:
        """Translate a Markdown chunk while preserving formatting and placeholders."""
        ...

    def translate_subtitles(self, cues: list[str], target_lang: str) -> list[str]:
        """Translate a batch of subtitle cue strings, returning a 1:1 list."""
        ...


class OllamaTranslator:
    """Local LLM translator backed by an Ollama HTTP server."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def check_health(self) -> bool:
        """Return True if the local Ollama server is reachable."""
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def translate_markdown(self, text: str, target_lang: str) -> str:
        raise NotImplementedError("Markdown translation will be implemented in the article pipeline step.")

    def translate_subtitles(self, cues: list[str], target_lang: str) -> list[str]:
        raise NotImplementedError("Subtitle translation will be implemented in the video pipeline step.")
