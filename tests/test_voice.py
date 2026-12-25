"""Voice questions: the transcription endpoint and its errors. The speech model is faked, so nothing is downloaded."""

from __future__ import annotations

import io
import sys
import wave
from types import SimpleNamespace

import httpx
import pytest

from research_assistant import voice
from research_assistant.agents.runner import save_outputs
from research_assistant.api import main

pytestmark = pytest.mark.asyncio
JOB = "abcdef123456"
URL = f"/research/{JOB}/transcribe"


def wav(seconds=0.5, rate=16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x40" * int(seconds * rate))  # every sample is 0.5
    return buf.getvalue()


class FakeModel:
    def __init__(self, *texts):
        self.texts, self.calls = texts, []

    def transcribe(self, audio, **options):
        self.calls.append((audio, options))
        return iter(SimpleNamespace(text=t) for t in self.texts), None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(voice, "_model", None)
    save_outputs({"question": "q", "selected": [{"paper_id": "a", "title": "LoRA: Low-Rank Adaptation"}]}, JOB)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")


async def test_transcribe_uses_paper_titles_as_a_hint(client, monkeypatch):
    model = FakeModel(" What rank does LoRA use", " on GLUE?")
    monkeypatch.setattr(voice, "_model", model)
    r = await client.post(URL, content=wav())
    assert r.status_code == 200 and r.json() == {"text": "What rank does LoRA use on GLUE?"}
    audio, options = model.calls[0]
    assert audio.shape == (8000,) and audio.dtype == "float32" and audio[0] == 0.5
    assert "LoRA: Low-Rank Adaptation" in options["initial_prompt"]
    assert options["vad_filter"] and options["language"] is None


async def test_silence_and_long_speech(client, monkeypatch):
    monkeypatch.setattr(voice, "_model", FakeModel())
    assert (await client.post(URL, content=wav())).json() == {"text": ""}
    monkeypatch.setattr(voice, "_model", FakeModel("a" * 3000))
    assert len((await client.post(URL, content=wav())).json()["text"]) == 2000  # the chat's own limit


async def test_unreadable_audio(client):
    r = await client.post(URL, content=b"not audio")
    assert r.status_code == 400 and "record it again" in r.json()["detail"]
    r = await client.post(URL, content=wav(rate=44_100))
    assert r.status_code == 400 and "16 kHz" in r.json()["detail"]


async def test_rejected_requests(client, monkeypatch):
    assert (await client.post("/research/ffffffffffff/transcribe", content=wav())).status_code == 404
    assert (await client.post(URL, content=b"")).status_code == 400
    monkeypatch.setattr(main, "MAX_AUDIO_BYTES", 3)
    assert (await client.post(URL, content=wav())).status_code == 413


async def test_missing_package_says_how_to_install_it(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # makes the import fail
    r = await client.post(URL, content=wav())
    assert r.status_code == 503 and '.[voice]' in r.json()["detail"]
