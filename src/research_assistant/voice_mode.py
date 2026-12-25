"""Voice mode: speaks an answer while the agent is still writing it.

The agent streams events (see agents/chat.py). `with_speech` passes them on and adds "audio" events: each finished
sentence is spoken as soon as it is written, while the agent carries on. In voice mode the agent writes a short
spoken answer first and puts the rest under a DETAILS heading, which is shown but not spoken.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import logging
import re
import threading
from collections.abc import AsyncIterator

from research_assistant import speech, voice
from research_assistant.config import get_settings
from research_assistant.errors import describe_error

log = logging.getLogger(__name__)

LOOKING = "Let me check the papers."  # said when the agent starts a lookup, to fill the wait
MAX_SPOKEN_CHARS = 800  # in case the model ignores the instruction to be brief
DETAILS = re.compile(r"^#{1,6}\s*Details\b", re.M | re.I)
_warming = threading.Lock()


def _say(text: str) -> bytes:
    settings = get_settings()
    return speech.synthesize(text, settings.tts_voice, settings.tts_speed)


def missing_packages() -> bool:
    return any(importlib.util.find_spec(name) is None for name in ("faster_whisper", "kokoro_onnx"))


def warm_up() -> None:
    """Load both models, so the first question doesn't wait for them. Blocking: call it from a worker thread."""
    if not _warming.acquire(blocking=False):
        return  # already running
    try:
        _say(LOOKING)
        voice.get_model()
    except Exception:  # the question itself will report the problem
        log.exception("loading the voice models failed")
    finally:
        _warming.release()


class SentenceCutter:
    """Takes an answer as it grows and returns the newly finished sentences, ready to speak."""

    def __init__(self) -> None:
        self.text = ""
        self._done = 0  # how much of the text was already returned
        self._spoken = 0
        self._cited: list[str] = []  # the source named last, so it isn't repeated in every sentence

    def add(self, delta: str) -> list[str]:
        self.text += delta
        return self._cut(final=False)

    def finish(self) -> list[str]:
        return self._cut(final=True)

    def restart(self) -> None:
        """The text so far was a remark before a lookup, not the answer."""
        self.text, self._done = "", 0

    def _cut(self, final: bool) -> list[str]:
        details = DETAILS.search(self.text)
        rest = self.text[self._done:details.start() if details else None]
        end = len(rest) if final or details else self._last_boundary(rest)
        parts = speech.speakable(rest[:end], self._cited) if end > 0 else []
        self._done += max(end, 0)
        allowed = []
        for part in parts:
            if self._spoken >= MAX_SPOKEN_CHARS:
                break
            self._spoken += len(part)
            allowed.append(part)
        return allowed

    @staticmethod
    def _last_boundary(text: str) -> int:
        """End of the last finished sentence or paragraph, but never inside a table, code block or equation."""
        ends = [m.end() for m in speech.SENTENCE_END.finditer(text)] + [m.end() for m in re.finditer(r"\n\s*\n", text)]
        for end in sorted(ends, reverse=True):
            head = text[:end]
            if head.count("```") % 2 or head.count("$$") % 2 or head.count("\\[") != head.count("\\]"):
                continue
            if head.rstrip().rsplit("\n", 1)[-1].lstrip().startswith("|") and not re.search(r"\n\s*\n$", head):
                continue
            return end
        return 0


async def with_speech(events: AsyncIterator[dict]) -> AsyncIterator[dict]:
    """The agent's events plus {"type": "audio", "audio": <base64 WAV>}, in the order to play them.

    If speech fails, one "speech_error" is sent and the written answer continues.
    """
    out: asyncio.Queue[dict | None] = asyncio.Queue()
    to_say: asyncio.Queue[str | None] = asyncio.Queue()

    async def read_agent() -> None:
        cutter, silent = SentenceCutter(), True
        try:
            async for event in events:
                out.put_nowait(event)
                parts = []
                if event["type"] == "text":
                    parts = cutter.add(event["delta"])
                elif event["type"] == "reset":
                    cutter.restart()
                elif event["type"] == "step" and silent:
                    parts = [LOOKING]
                elif event["type"] == "done":
                    parts = cutter.finish()
                for part in parts:
                    silent = False
                    to_say.put_nowait(part)
        except Exception as exc:
            log.exception("voice answer failed")
            out.put_nowait({"type": "error", "detail": describe_error(exc)})
        finally:
            to_say.put_nowait(None)

    async def speak() -> None:
        try:
            while (part := await to_say.get()) is not None:
                audio = await asyncio.to_thread(_say, part)
                out.put_nowait({"type": "audio", "audio": base64.b64encode(audio).decode()})
        except Exception as exc:
            log.exception("speech failed")
            detail = str(exc) if isinstance(exc, voice.VoiceUnavailable) else describe_error(exc)
            out.put_nowait({"type": "speech_error", "detail": detail})

    async def run_both() -> None:
        try:
            await asyncio.gather(read_agent(), speak())
        finally:
            out.put_nowait(None)

    # The agent runs in its own task: its MCP sessions must be opened and closed by the same one.
    task = asyncio.create_task(run_both())
    try:
        while (event := await out.get()) is not None:
            yield event
    finally:  # also when the listener has gone away
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
