"""Reads chat answers aloud with Kokoro, a text-to-speech model that runs on this machine.

`speakable` turns a Markdown answer into short parts of plain text, and `synthesize` speaks one part. Answers can
be several minutes long, so the UI asks for the parts one by one and plays the first while the next is generated.
"""

from __future__ import annotations

import hashlib
import io
import re
import threading
import wave
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np

from research_assistant.config import get_settings
from research_assistant.voice import VoiceUnavailable

MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODEL_FILES = {  # name -> sha256. The int8 model is the smallest and, on a CPU, the fastest.
    "kokoro-v1.0.int8.onnx": "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
FIRST_PART_CHARS = 120  # short, so that speech starts quickly
PART_CHARS = 200

_model = None
_model_lock = threading.Lock()
_speak_lock = threading.Lock()  # espeak, which Kokoro uses for pronunciation, is not thread-safe


# ---------------------------------------------------------------------------- text

SYMBOLS = {"±": " plus or minus ", "≈": " about ", "~": " about ", "→": " to ", "×": " times ", "≤": " at most ",
           "≥": " at least ", "≠": " is not equal to ", "&": " and ", "…": ", ", "->": ", ", "\\*": " star "}
# Names Kokoro would otherwise spell out. Add others here as you hear them.
PRONOUNCE = {r"\bLoRA\b": "Lora", r"\bQLoRA\b": "Q Lora"}
TABLE = re.compile(r"(?:^[ \t]*\|.*(?:\n|$)){2,}", re.M)
BLOCK_MATH = re.compile(r"\$\$.+?\$\$|\\\[.+?\\\]", re.S)
INLINE_MATH = re.compile(r"\$(?=\S)([^$\n]+?)(?<=\S)\$(?!\d)|\\\((.+?)\\\)")
CITATION = re.compile(r"\s*\[(\d+(?:\s*[,–-]\s*\d+)*)\](?!\()")
SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"”')]))(?<!e\.g\.)(?<!i\.e\.)(?<!et al\.)(?<!vs\.)(?<!Fig\.)(?<!Eq\.)\s+")


def _say_math(match: re.Match) -> str:
    tex = match[1] or match[2]
    if len(tex) > 30 or re.search(r"\\(?:frac|sum|int|prod|begin|sqrt)|[{}].*[{}].*[{}].*[{}]", tex):
        return "an expression shown on screen"
    tex = re.sub(r"\\(?:text|mathrm|mathbf|mathcal|operatorname)\b", "", tex).replace("\\times", " times ")
    return re.sub(r"\s+", " ", re.sub(r"[\\{}_^]", " ", tex.replace("=", " equals "))).strip()


def _plain(markdown: str, cited: list[str]) -> str:
    """One sentence-like line per Markdown block, without markup."""
    text = markdown.replace("\r\n", "\n")
    text = re.sub(r"```.*?(?:```|\Z)", "\n\nThere is a code block on screen.\n\n", text, flags=re.S)
    text = TABLE.sub("\n\nThere is a table on screen.\n\n", text)
    text = BLOCK_MATH.sub(" an equation shown on screen ", text)
    text = INLINE_MATH.sub(_say_math, text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)

    def cite(match: re.Match) -> str:
        """Names a source only when it changes: "source 1" after every sentence is tiring to listen to."""
        last = match[1]
        if cited == [last]:
            return ""
        cited[:] = [last]
        spoken = re.sub(r"\s*[–-]\s*", " to ", re.sub(r"\s*,\s*", ", ", last))
        spoken = re.sub(r", (\d+)$", r" and \1", spoken)
        comma = "" if re.search(r"(?:^|\b(?:see|and|or|in|by|from|of|to|with|than)|[(,:])$", match.string[:match.start()],
                                 re.I) else ","
        return f"{comma} source{'' if last.isdigit() else 's'} {spoken}"

    text = CITATION.sub(cite, text)
    for symbol, spoken in SYMBOLS.items():
        text = text.replace(symbol, spoken)
    text = re.sub(r"(?<=\d)\s*–\s*(?=\d)", " to ", text)
    text = re.sub(r"`|\*+|(?<!\w)_+|_+(?!\w)", "", text)
    text = re.sub(r"(?<=\w)_(?=\w)", " ", text)
    text = re.sub(r"(?<=\S) \+ (?=\S)", " plus ", re.sub(r"(?<=\S) ?= ?(?=\S)", " equals ", text))

    for name, spoken in PRONOUNCE.items():
        text = re.sub(name, spoken, text)

    lines: list[str] = []
    new_block = True
    for raw in text.split("\n"):
        starts_block = bool(re.match(r"\s*(?:#{1,6}\s|[-+•]\s|\d+[.)]\s)", raw))
        line = re.sub(r"^\s*(?:>\s*)*(?:#{1,6}\s+|[-+•]\s+)?", "", raw).strip()
        line = re.sub(r"\s+", " ", re.sub(r"\s+([,.;:!?])", r"\1", line))
        if not re.search(r"\w", line):  # blank lines, rules (---)
            new_block = True
            continue
        if new_block or starts_block or not lines:
            lines.append(line)
        else:
            lines[-1] += " " + line
        new_block = raw.lstrip().startswith("#")  # a heading ends at its line
    return "\n".join(re.sub(r"[,:;]+$", "", x) + ("" if re.search(r"[.!?][\"”')]*$", x) else ".") for x in lines)


def speakable(markdown: str, cited: list[str] | None = None) -> list[str]:
    """The answer as plain text to read aloud, cut at sentence ends into parts of a few seconds each.

    Pass the same `cited` list for successive pieces of one answer: it remembers the source named last.
    """
    parts: list[str] = []
    for line in _plain(markdown, [] if cited is None else cited).split("\n"):
        for sentence in SENTENCE_END.split(line):
            # A sentence longer than a part is cut at a space.
            for piece in re.findall(rf".{{1,{PART_CHARS}}}(?:\s+|$)|\S{{{PART_CHARS}}}", sentence):
                piece = piece.strip()
                limit = FIRST_PART_CHARS if len(parts) == 1 else PART_CHARS
                if parts and len(parts[-1]) + len(piece) < limit:
                    parts[-1] += " " + piece
                elif piece:
                    parts.append(piece)
    return parts


# ---------------------------------------------------------------------------- audio

def _download(name: str, sha256: str, folder: Path) -> Path:
    path = folder / name
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    tmp, digest = path.with_suffix(".part"), hashlib.sha256()
    with httpx.stream("GET", MODEL_URL + name, follow_redirects=True, timeout=60) as resp, tmp.open("wb") as f:
        resp.raise_for_status()
        for chunk in resp.iter_bytes():
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != sha256:
        tmp.unlink()
        raise RuntimeError(f"The download of {name} is damaged. Please try again.")
    tmp.replace(path)
    return path


def get_model():
    """Load Kokoro once, downloading its files into data/models/kokoro the first time."""
    global _model
    with _model_lock:
        if _model is None:
            try:
                from kokoro_onnx import Kokoro
            except ImportError as exc:
                raise VoiceUnavailable('Reading aloud is not installed. Run pip install -e ".[voice]" and restart '
                                       "ra-api.") from exc
            folder = get_settings().data_dir / "models" / "kokoro"
            _model = Kokoro(*(str(_download(name, sha, folder)) for name, sha in MODEL_FILES.items()))
        return _model


@lru_cache(maxsize=64)  # so listening again is instant
def synthesize(text: str, voice: str, speed: float) -> bytes:
    """Speak one part as a 16-bit mono WAV. Blocking: call it from a worker thread."""
    model = get_model()
    with _speak_lock:
        samples, rate = model.create(text, voice=voice, speed=speed, lang="en-gb" if voice.startswith("b") else "en-us")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()
