"""Article fetching, Markdown extraction, and chunked translation."""

from __future__ import annotations

from dataclasses import dataclass

from wytranslate.translate import Translator


@dataclass(slots=True)
class Article:
    """Extracted article metadata and Markdown body."""

    url: str
    title: str
    markdown: str


def fetch_article(url: str) -> Article:
    """Fetch a web page and extract clean Markdown using trafilatura."""
    raise NotImplementedError("Article fetching will be implemented next.")


def chunk_markdown(markdown: str, max_chars: int = 2000) -> list[str]:
    """Split Markdown into translation-sized chunks without breaking structure."""
    raise NotImplementedError("Markdown chunking will be implemented next.")


def translate_article(article: Article, translator: Translator, target_lang: str) -> Article:
    """Translate an Article's title and Markdown body."""
    raise NotImplementedError("Article translation will be implemented next.")
