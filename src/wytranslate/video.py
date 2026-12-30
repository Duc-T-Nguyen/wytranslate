"""Video audio extraction, Whisper transcription, and SRT subtitle translation."""

from __future__ import annotations

from pathlib import Path

import srt

from wytranslate.translate import Translator


def extract_audio(video_path: Path, output_wav: Path) -> Path:
    """Extract 16 kHz mono WAV audio from a local MP4 using ffmpeg."""
    raise NotImplementedError("Audio extraction will be implemented next.")


def transcribe_audio(wav_path: Path, whisper_model: str = "mlx-community/whisper-small-mlx") -> list[srt.Subtitle]:
    """Transcribe WAV audio into timed SRT subtitle cues using mlx-whisper."""
    raise NotImplementedError("Whisper transcription will be implemented next.")


def translate_subtitles(
    subtitles: list[srt.Subtitle],
    translator: Translator,
    target_lang: str,
    batch_size: int = 20,
) -> list[srt.Subtitle]:
    """Translate subtitle text in batches while keeping original timestamps intact."""
    raise NotImplementedError("Subtitle translation will be implemented next.")
