"""Translation engine interfaces and local Ollama client."""

from __future__ import annotations

import json
import re
import time
from typing import Protocol

import httpx

MARKDOWN_SYSTEM_PROMPT = (
    "You are a precise technical translator. "
    "Translate ALL natural-language text completely into {target_lang}, "
    "leaving no untranslated source words. "
    "Preserve all Markdown syntax, URLs, and placeholders (such as __CODE_BLOCK_0__) verbatim; "
    "output only the translation with no commentary or wrapping fences."
)

_LANG_NAMES: dict[str, str] = {
    "en": "English",
    "vi": "Vietnamese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "pt": "Portuguese",
    "ru": "Russian",
    "it": "Italian",
    "ar": "Arabic",
}


def resolve_language_name(target_lang: str) -> str:
    """Expand common ISO language codes to full names so local LLMs follow instructions reliably."""
    cleaned = target_lang.strip()
    return _LANG_NAMES.get(cleaned.lower(), cleaned)


SUBTITLE_BATCH_SYSTEM_PROMPT = (
    "You are a professional subtitle translator. "
    "Translate the values of the provided JSON object into natural, concise {target_lang} subtitles. "
    "Rules:\n"
    "1. Return a valid JSON object with the EXACT same string keys as the input.\n"
    "2. Keep each cue concise and suitable for on-screen subtitles.\n"
    "3. Output ONLY the JSON object."
)

SUBTITLE_SINGLE_SYSTEM_PROMPT = (
    "You are a professional subtitle translator. "
    "Translate the following single subtitle line into natural, concise {target_lang}. "
    "Output ONLY the translated text with no quotes or commentary."
)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


class Translator(Protocol):
    """Protocol for pluggable self-hosted translation backends."""

    def check_health(self) -> bool:
        """Return True if the translation backend is reachable."""
        ...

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
        max_retries: int = 2,
        retry_delay: float = 1.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client = client

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(timeout=self.timeout)

    def _close_if_owned(self, client: httpx.Client) -> None:
        if self._client is None:
            client.close()

    def check_health(self) -> bool:
        """Return True if the local Ollama server is reachable."""
        client = self._get_client()
        try:
            response = client.get(f"{self.base_url}/api/tags", timeout=5.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False
        finally:
            self._close_if_owned(client)

    def _chat(
        self,
        system_prompt: str,
        user_content: str,
        *,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "options": {"temperature": 0.1},
        }
        if json_mode:
            payload["format"] = "json"

        last_error: Exception | None = None
        client = self._get_client()
        try:
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.post(f"{self.base_url}/api/chat", json=payload)
                    response.raise_for_status()
                    data = response.json()
                    content = data.get("message", {}).get("content")
                    if not isinstance(content, str):
                        raise ValueError(f"Unexpected Ollama response payload: {data}")
                    return content.strip()
                except (httpx.HTTPError, ValueError) as exc:
                    last_error = exc
                    if attempt < self.max_retries and self.retry_delay > 0:
                        time.sleep(self.retry_delay * (attempt + 1))
        finally:
            self._close_if_owned(client)

        raise RuntimeError(
            f"Ollama request failed after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error

    def translate_markdown(self, text: str, target_lang: str) -> str:
        """Translate Markdown content while preserving syntax and code-block placeholders."""
        if not text.strip():
            return text
        lang_name = resolve_language_name(target_lang)
        system = MARKDOWN_SYSTEM_PROMPT.format(target_lang=lang_name)
        return self._chat(system, text)

    def translate_subtitles(self, cues: list[str], target_lang: str) -> list[str]:
        """Translate subtitle cues as indexed JSON, falling back to per-cue translation if malformed."""
        if not cues:
            return []

        lang_name = resolve_language_name(target_lang)
        indexed = {str(i): cue for i, cue in enumerate(cues)}
        system = SUBTITLE_BATCH_SYSTEM_PROMPT.format(target_lang=lang_name)
        raw = self._chat(system, json.dumps(indexed, ensure_ascii=False), json_mode=True)

        parsed = _parse_indexed_json(raw, expected_count=len(cues))
        if parsed is not None:
            return parsed

        # Fallback: translate line-by-line so timestamps always remain 1:1 aligned.
        single_system = SUBTITLE_SINGLE_SYSTEM_PROMPT.format(target_lang=lang_name)
        return [self._chat(single_system, cue) if cue.strip() else "" for cue in cues]


def _parse_indexed_json(raw: str, expected_count: int) -> list[str] | None:
    """Parse an indexed JSON mapping {"0": ..., "1": ...} into an ordered list, or None if invalid."""
    cleaned = raw.strip()
    match = _JSON_FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict) or len(data) != expected_count:
        return None

    result: list[str] = []
    for idx in range(expected_count):
        key = str(idx)
        if key not in data or not isinstance(data[key], str):
            return None
        result.append(data[key].strip())
    return result
