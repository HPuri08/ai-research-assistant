"""Section-aware chunking: chunks never cross section boundaries, so retrieved text keeps its context."""

from __future__ import annotations

import re

from research_assistant.models import Section


def chunk_sections(sections: list[Section], chunk_size: int = 1200, overlap: int = 200) -> list[dict]:
    """Return [{'text', 'section', 'chunk_index'}]. Splits on sentence boundaries where possible."""
    chunks: list[dict] = []
    for section in sections:
        sentences = re.split(r"(?<=[.!?])\s+", section.text.strip())
        buf = ""
        for sentence in sentences:
            if len(sentence) > chunk_size:  # pathological sentence (tables, equations): hard split
                for i in range(0, len(sentence), chunk_size - overlap):
                    _emit(chunks, section.title, (buf + " " + sentence[i:i + chunk_size]).strip())
                    buf = ""
                continue
            if len(buf) + len(sentence) + 1 > chunk_size and buf:
                _emit(chunks, section.title, buf)
                buf = buf[-overlap:].split(" ", 1)[-1] if overlap else ""
            buf = f"{buf} {sentence}".strip()
        if buf.strip():
            _emit(chunks, section.title, buf)
    return chunks


def _emit(chunks: list[dict], section: str, text: str) -> None:
    if len(text) < 40:
        return
    chunks.append({"text": text, "section": section, "chunk_index": len(chunks)})
