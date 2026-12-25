"""Reading answers aloud: Markdown to speakable text, the endpoint and the model download. Kokoro is faked."""

from __future__ import annotations

import base64
import hashlib
import io
import sys
import wave

import httpx
import numpy as np
import pytest
import respx

from research_assistant import speech
from research_assistant.api import main


def said(markdown: str) -> str:
    return " ".join(speech.speakable(markdown))


@pytest.mark.parametrize("markdown, spoken", [
    ("## Results\nIt **works** `well`", "Results. It works well."),
    ("- one\n- two\n\n---\n1. three", "one. two. 1. three."),
    ("Good [1]. Really [1]. Others differ [2, 3], see [1-3].",
     "Good, source 1. Really. Others differ, sources 2 and 3, see sources 1 to 3."),
    ("Before.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nAfter.", "Before. There is a table on screen. After."),
    ("```python\nx = 1\n```", "There is a code block on screen."),
    ("Rank $r = 8$ costs $5 to $10.", "Rank r equals 8 costs $5 to $10."),
    (r"So $$\frac{a}{b}$$ holds, with $\alpha$.", "So an equation shown on screen holds, with alpha."),
    ("See [the paper](https://x.org/a_b) or https://x.org.", "See the paper or a link"),
    ("LoRA and QLoRA", "Lora and Q Lora"),
    ("W_0 is _frozen_; 3–5% on A\\*.", "W 0 is frozen; 3 to 5% on A star."),
])
def test_markdown_is_made_speakable(markdown, spoken):
    assert said(markdown).rstrip(".") == spoken.rstrip(".")


def test_long_answers_are_split_at_sentences_without_losing_text():
    sentence = "Smith et al. report that adapters are nearly as accurate as full fine-tuning."
    parts = speech.speakable(" ".join([sentence] * 20) + " " + "word " * 100 + "x" * 500)
    assert parts[0] == sentence  # short first part, not cut after "et al."
    assert all(len(p) <= speech.PART_CHARS for p in parts)
    text = "".join(parts).replace(" ", "")
    assert text.count("Smithetal.") == 20 and text.count("word") == 100 and text.count("x") == 500
    assert speech.speakable("---\n\n") == []


class FakeKokoro:
    def __init__(self):
        self.calls = []

    def create(self, text, voice, speed, lang):
        self.calls.append((text, voice, speed, lang))
        return np.full(2400, 0.5, dtype=np.float32), 24_000


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(speech, "_model", None)
    speech.synthesize.cache_clear()
    yield httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")
    speech.synthesize.cache_clear()


async def test_speech_endpoint(client, monkeypatch):
    model = FakeKokoro()
    monkeypatch.setattr(speech, "_model", model)
    text = "LoRA uses rank 8 [1]. " + "It is cheap to train and easy to share with others. " * 5
    first = (await client.post("/speech", json={"text": text})).json()
    assert first["parts"] == len(speech.speakable(text)) > 1
    with wave.open(io.BytesIO(base64.b64decode(first["audio"]))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (24_000, 1, 2, 2400)
    assert model.calls[0][0].startswith("Lora uses rank 8, source 1.") and model.calls[0][1:] == ("af_heart", 1.0, "en-us")

    await client.post("/speech", json={"text": text})
    assert len(model.calls) == 1  # listening again uses the cache
    assert (await client.post("/speech", json={"text": text, "part": 99})).status_code == 400
    assert (await client.post("/speech", json={"text": "---"})).status_code == 400
    assert (await client.post("/speech", json={"text": ""})).status_code == 422


async def test_missing_package_says_how_to_install_it(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)  # makes the import fail
    r = await client.post("/speech", json={"text": "Hello."})
    assert r.status_code == 503 and ".[voice]" in r.json()["detail"]


def test_model_download_is_verified_and_kept(tmp_path):
    with respx.mock:
        route = respx.get(speech.MODEL_URL + "m.onnx").mock(return_value=httpx.Response(200, content=b"weights"))
        with pytest.raises(RuntimeError, match="damaged"):
            speech._download("m.onnx", "0" * 64, tmp_path)
        assert not list(tmp_path.iterdir())
        for _ in range(2):
            path = speech._download("m.onnx", hashlib.sha256(b"weights").hexdigest(), tmp_path)
        assert path.read_bytes() == b"weights" and route.call_count == 2
