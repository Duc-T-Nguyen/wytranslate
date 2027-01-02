"""Article fetching, Markdown extraction, and chunked translation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

import trafilatura

from wytranslate.translate import Translator, call_translate_markdown

# Matches fenced code blocks delimited by ``` or ~~~ (with optional language info).
_FENCED_CODE_RE = re.compile(
    r"(^```[^\n]*\n.*?^```[ \t]*$|^~~~[^\n]*\n.*?^~~~[ \t]*$)",
    re.MULTILINE | re.DOTALL,
)
_HEADING_RE = re.compile(r"^#{1,6}\s+")
_HEADING_SPLIT_RE = re.compile(r"\n(?=#{1,6}\s+)")


@dataclass(slots=True)
class Article:
    """Extracted article metadata and Markdown body."""

    url: str
    title: str
    markdown: str
    author: str | None = None
    date: str | None = None


def fetch_article(url: str) -> Article:
    """Fetch a web page and extract clean Markdown plus metadata using trafilatura."""
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        raise RuntimeError(f"Failed to download URL: {url}")

    extracted = trafilatura.extract(
        downloaded,
        output_format="markdown",
        include_links=True,
        include_formatting=True,
        url=url,
    )
    if not extracted or not extracted.strip():
        raise ValueError(
            f"Could not extract readable article content from {url}. "
            "The page may require JavaScript rendering or be behind a paywall."
        )

    metadata = trafilatura.extract_metadata(downloaded, default_url=url)
    title = (metadata.title.strip() if metadata and metadata.title else "") or _fallback_title_from_url(url)
    author = metadata.author.strip() if metadata and metadata.author else None
    date = metadata.date.strip() if metadata and metadata.date else None
    return Article(
        url=url,
        title=title,
        markdown=extracted.strip(),
        author=author,
        date=date,
    )


def extract_code_blocks(markdown: str) -> tuple[str, dict[str, str]]:
    """Replace fenced code blocks with stable placeholder tokens so translation never mutates code."""
    placeholders: dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        token = f"__CODE_BLOCK_{len(placeholders)}__"
        placeholders[token] = match.group(0)
        return token

    protected = _FENCED_CODE_RE.sub(_replace, markdown)
    return protected, placeholders


def restore_code_blocks(markdown: str, placeholders: dict[str, str]) -> str:
    """Restore previously extracted fenced code blocks from their placeholders."""
    restored = markdown
    for token, block in placeholders.items():
        restored = restored.replace(token, block)
    return restored


def chunk_markdown(
    markdown: str,
    max_chars: int = 2500,
    min_chars: int = 1500,
) -> list[str]:
    """Split Markdown by headings and double newlines into ~1,500-2,500 char chunks."""
    if not markdown.strip():
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    effective_min = min(min_chars, max_chars)

    # Split on double newlines first, and also separate ATX headings preceded by a single newline.
    blocks: list[str] = []
    for raw_para in re.split(r"\n{2,}", markdown.strip()):
        for part in _HEADING_SPLIT_RE.split(raw_para.strip()):
            cleaned = part.strip()
            if cleaned:
                blocks.append(cleaned)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        is_heading = bool(_HEADING_RE.match(block))

        # Prefer starting a new chunk at a heading once the current chunk reached effective_min.
        if is_heading and current and current_len >= effective_min:
            chunks.append("\n\n".join(current))
            current = [block]
            current_len = len(block)
            continue

        if len(block) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            chunks.extend(_split_oversized_paragraph(block, max_chars))
            continue

        added_len = len(block) + (2 if current else 0)
        if current and current_len + added_len > max_chars:
            chunks.append("\n\n".join(current))
            current = [block]
            current_len = len(block)
        else:
            current.append(block)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def translate_article(
    article: Article,
    translator: Translator,
    target_lang: str,
    max_chars: int = 2500,
    min_chars: int = 1500,
) -> Article:
    """Translate an Article's title and Markdown body while keeping code blocks intact."""
    translated_title = (
        translator.translate_markdown(article.title, target_lang).strip() if article.title else ""
    )

    protected_md, placeholders = extract_code_blocks(article.markdown)
    chunks = chunk_markdown(protected_md, max_chars=max_chars, min_chars=min_chars)
    translated_chunks: list[str] = []
    prev_context: str | None = translated_title or None

    for chunk in chunks:
        translated = call_translate_markdown(translator, chunk, target_lang, context=prev_context).strip()
        if translated:
            translated_chunks.append(translated)
            prev_context = _extract_trailing_context(translated) or prev_context

    rejoined = "\n\n".join(translated_chunks)
    restored_md = restore_code_blocks(rejoined, placeholders)

    return Article(
        url=article.url,
        title=translated_title or article.title,
        markdown=restored_md,
        author=article.author,
        date=article.date,
    )


def _extract_trailing_context(text: str, max_sentences: int = 2, max_chars: int = 300) -> str:
    """Extract the last 1-2 translated sentences (ignoring code placeholders) for cross-chunk continuity."""
    cleaned = re.sub(r"__CODE_BLOCK_\d+__", "", text)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", cleaned) if s.strip()]
    tail = " ".join(sentences[-max_sentences:]) if sentences else cleaned
    return tail[-max_chars:].strip()


def format_article_markdown(article: Article) -> str:
    """Format an Article as a complete Markdown document, prepending `# Title` if absent."""
    body = article.markdown.strip()
    clean_title = _clean_heading_title(article.title)
    if clean_title and not body.startswith("# "):
        return f"# {clean_title}\n\n{body}\n"
    return f"{body}\n"


def _clean_heading_title(title: str) -> str:
    """Strip accidental heading hashes or wrapping bold markers from a translated title."""
    cleaned = title.strip().lstrip("#").strip()
    if len(cleaned) >= 4 and cleaned.startswith("**") and cleaned.endswith("**"):
        cleaned = cleaned[2:-2].strip()
    return cleaned


def _split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split a single paragraph larger than max_chars by lines, then by whitespace."""
    pieces: list[str] = []
    lines = paragraph.splitlines()
    buf = ""
    for line in lines:
        if len(line) > max_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            # Split long line by words
            word_buf = ""
            for word in line.split():
                candidate = f"{word_buf} {word}".strip()
                if word_buf and len(candidate) > max_chars:
                    pieces.append(word_buf)
                    word_buf = word
                else:
                    word_buf = candidate
            if word_buf:
                pieces.append(word_buf)
            continue

        candidate = f"{buf}\n{line}" if buf else line
        if buf and len(candidate) > max_chars:
            pieces.append(buf)
            buf = line
        else:
            buf = candidate

    if buf:
        pieces.append(buf)
    return pieces


def _fallback_title_from_url(url: str) -> str:
    parsed = urlparse(url)
    slug = parsed.path.rstrip("/").split("/")[-1]
    return slug.replace("-", " ").replace("_", " ").strip() or parsed.netloc or "article"
