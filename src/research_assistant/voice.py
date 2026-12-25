"""Local speech-to-text for voice questions in the Ask tab (faster-whisper).

The model runs on this machine, so recordings are never sent to a third party. Its weights are downloaded
from Hugging Face the first time they are needed.
"""

from __future__ import annotations

import io
import threading
import wave

import numpy as np

from research_assistant.config import get_settings

SAMPLE_RATE = 16_000  # what Whisper expects and what the UI records
MAX_TITLE_CHARS = 600  # Whisper only reads about 224 tokens of prompt

_model = None
_model_lock = threading.Lock()


class VoiceUnavailable(RuntimeError):
    """The optional speech-to-text package is not installed."""


class BadAudio(ValueError):
    """The recording is not the WAV format the UI records."""


def decode_wav(audio: bytes) -> np.ndarray:
    """16 kHz mono 16-bit WAV -> samples in [-1, 1].

    Decoded here because faster-whisper 1.2.1's own decoder fails with PyAV 19, which pip installs with it.
    """
    try:
        with wave.open(io.BytesIO(audio)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise BadAudio("The recording must be a 16 kHz mono 16-bit WAV file.")
            pcm = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise BadAudio("The recording could not be read. Please record it again.") from exc
    return np.frombuffer(pcm[:len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768


def get_model():
    """Load the Whisper model once. The lock stops two first requests from loading it twice."""
    global _model
    with _model_lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise VoiceUnavailable('Voice input is not installed. Run pip install -e ".[voice]" and restart '
                                       "ra-api.") from exc
            s = get_settings()
            _model = WhisperModel(s.stt_model, device=s.stt_device,
                                  compute_type="int8" if s.stt_device == "cpu" else "default")
        return _model


def vocabulary_hint(titles: list[str]) -> str | None:
    """Paper titles as a prompt, so Whisper spells names like "LoRA" the way the papers do."""
    joined = "; ".join(titles)[:MAX_TITLE_CHARS]
    return f"A question about these research papers: {joined}." if joined else None


def transcribe(audio: bytes, titles: list[str] | None = None) -> str:
    """Text of a short recording, or "" if nobody speaks in it. Blocking: call it from a worker thread."""
    samples = decode_wav(audio)
    if not samples.size:
        return ""
    segments, _ = get_model().transcribe(
        samples,
        language=get_settings().stt_language or None,
        initial_prompt=vocabulary_hint(titles or []),
        vad_filter=True,  # skip silence, for which Whisper otherwise invents text
    )
    return " ".join(s.text.strip() for s in segments).strip()
