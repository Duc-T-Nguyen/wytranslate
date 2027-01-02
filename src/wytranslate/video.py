"""Video audio extraction, Whisper transcription, and SRT subtitle translation."""

from __future__ import annotations

import shutil
import subprocess
import textwrap
from datetime import timedelta
from pathlib import Path

import srt

from wytranslate.translate import Translator, call_translate_subtitles


def check_ffmpeg() -> bool:
    """Return True if the ffmpeg binary is available on PATH."""
    return shutil.which("ffmpeg") is not None


def extract_audio(video_path: Path, output_wav: Path) -> Path:
    """Extract 16 kHz mono WAV audio from a local MP4 using ffmpeg."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg is not installed or not on PATH. Install it with: brew install ffmpeg")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {result.returncode}): {result.stderr.strip()}")
    return output_wav


def transcribe_audio(
    wav_path: Path,
    whisper_model: str = "mlx-community/whisper-small-mlx",
) -> list[srt.Subtitle]:
    """Transcribe WAV audio into timed SRT subtitle cues using mlx-whisper."""
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    import mlx_whisper  # Lazy import so CLI startup and unit tests stay fast.

    result = mlx_whisper.transcribe(str(wav_path), path_or_hf_repo=whisper_model)
    segments = result.get("segments", [])

    subtitles: list[srt.Subtitle] = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start_sec = max(0.0, float(seg.get("start", 0.0)))
        end_sec = max(start_sec, float(seg.get("end", start_sec)))
        subtitles.append(
            srt.Subtitle(
                index=len(subtitles) + 1,
                start=timedelta(seconds=start_sec),
                end=timedelta(seconds=end_sec),
                content=text,
            )
        )
    return subtitles


def wrap_subtitle_text(text: str, max_line_chars: int = 42, max_lines: int = 2) -> str:
    """Wrap subtitle text cleanly for on-screen readability without dropping words."""
    normalized = " ".join(text.split())
    if not normalized or max_line_chars <= 0:
        return normalized
    if len(normalized) <= max_line_chars:
        return normalized

    lines = textwrap.wrap(normalized, width=max_line_chars, break_long_words=False)
    if len(lines) <= max_lines:
        return "\n".join(lines)

    # Keep within max_lines by merging overflow into the final line so no text is lost.
    head = lines[: max_lines - 1]
    tail = " ".join(lines[max_lines - 1 :])
    return "\n".join([*head, tail])


def translate_subtitles(
    subtitles: list[srt.Subtitle],
    translator: Translator,
    target_lang: str,
    batch_size: int = 20,
    max_line_chars: int = 42,
) -> list[srt.Subtitle]:
    """Translate subtitle text in batches while keeping original timestamps and indices intact."""
    if not subtitles:
        return []
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    translated_all: list[srt.Subtitle] = []
    prev_context: str | None = None
    for offset in range(0, len(subtitles), batch_size):
        batch = subtitles[offset : offset + batch_size]
        source_texts = [cue.content for cue in batch]
        translated_texts = call_translate_subtitles(
            translator, source_texts, target_lang, context=prev_context
        )

        if len(translated_texts) != len(batch):
            raise RuntimeError(
                f"Translator returned {len(translated_texts)} cues for a batch of {len(batch)}"
            )

        for cue, translated_text in zip(batch, translated_texts, strict=True):
            translated_all.append(
                srt.Subtitle(
                    index=cue.index,
                    start=cue.start,
                    end=cue.end,
                    content=wrap_subtitle_text(translated_text, max_line_chars=max_line_chars),
                )
            )

        recent = [t.strip() for t in translated_texts[-2:] if t.strip()]
        if recent:
            prev_context = " ".join(recent)[-300:]

    return translated_all
