"""Voice mode: speech is generated while the answer is still being written. The voice itself is faked."""

from __future__ import annotations

import asyncio
import base64
import functools
import json

import httpx
import pytest
from fake_llm import ScriptedChatModel
from test_chat import JOB, chat_responder, run_job, system_text
from test_graph import api_mocks  # noqa: F401  (fixture re-export)

from research_assistant import voice, voice_mode
from research_assistant.agents import chat, prompts, runner
from research_assistant.api import main


@pytest.fixture(autouse=True)
def said(monkeypatch):
    spoken: list[str] = []

    def say(text):
        spoken.append(text)
        return text.encode()

    monkeypatch.setattr(voice_mode, "_say", say)
    return spoken


def cut(text: str, size: int = 3) -> list[str]:
    """Feed a text in small pieces, as a model writes it."""
    cutter = voice_mode.SentenceCutter()
    out = [part for i in range(0, len(text), size) for part in cutter.add(text[i:i + size])]
    return out + cutter.finish()


def test_sentences_are_cut_as_they_finish():
    cutter = voice_mode.SentenceCutter()
    assert cutter.add("LoRA uses rank 8 [1]. It is") == ["Lora uses rank 8, source 1."]
    assert cutter.add(" cheap [1]") == []
    assert cutter.finish() == ["It is cheap."]  # the source is not named again


def test_details_and_long_answers_are_not_spoken():
    assert cut("Rank eight. It works.\n\n### Details\n- r = 8 on GLUE. More.") == ["Rank eight.", "It works."]
    assert cut("### Details\nOnly on screen.") == []
    spoken = cut("This is one sentence of a very long answer. " * 100)
    assert voice_mode.MAX_SPOKEN_CHARS <= sum(map(len, spoken)) < voice_mode.MAX_SPOKEN_CHARS + 200


def test_tables_and_code_are_not_cut_in_the_middle():
    text = "See this.\n\n| a. b | c |\n|---|---|\n| d. e | f |\n\nThen:\n\n```\nx. y\n\nz. w\n```\n\nDone."
    assert " ".join(cut(text)) == "See this. There is a table on screen. Then. There is a code block on screen. Done."


async def collect(events) -> list[dict]:
    return [e async for e in voice_mode.with_speech(events)]


def audio(events) -> list[str]:
    return [base64.b64decode(e["audio"]).decode() for e in events if e["type"] == "audio"]


async def test_speech_starts_before_the_answer_is_finished():
    heard_first = asyncio.Event()

    async def agent():
        yield {"type": "step", "tool": "search_full_text", "args": {}}
        yield {"type": "text", "delta": "First sentence. Second"}
        await asyncio.wait_for(heard_first.wait(), 5)  # the agent only goes on once the listener heard it
        yield {"type": "text", "delta": " sentence."}
        yield {"type": "done", "message": {}}

    events = []
    async for event in voice_mode.with_speech(agent()):
        events.append(event)
        if audio(events)[-1:] == ["First sentence."]:
            heard_first.set()
    assert audio(events) == [voice_mode.LOOKING, "First sentence.", "Second sentence."]


async def test_remarks_before_a_lookup_are_discarded():
    async def agent():
        for event in ({"type": "text", "delta": "Checking that. Unfinished"}, {"type": "reset"},
                      {"type": "step", "tool": "read_section", "args": {}}, {"type": "text", "delta": "Rank 8."},
                      {"type": "done", "message": {}}):
            yield event

    assert audio(await collect(agent())) == ["Checking that.", "Rank 8."]


async def test_a_broken_voice_does_not_stop_the_answer(monkeypatch):
    def broken(text):
        raise voice.VoiceUnavailable("Reading aloud is not installed.")

    async def agent():
        yield {"type": "text", "delta": "One. Two. "}
        await asyncio.sleep(0.05)
        yield {"type": "done", "message": {"content": "One. Two."}}

    monkeypatch.setattr(voice_mode, "_say", broken)
    events = await collect(agent())
    assert [e["type"] for e in events] == ["text", "speech_error", "done"]


async def test_agent_failure_and_a_listener_who_leaves():
    async def failing():
        yield {"type": "text", "delta": "One. Tw"}
        raise RuntimeError("model is down")

    events = await collect(failing())
    assert "model is down" in next(e["detail"] for e in events if e["type"] == "error")

    closed = asyncio.Event()

    async def endless():
        try:
            yield {"type": "text", "delta": "One. "}
            await asyncio.sleep(60)
        finally:
            closed.set()

    stream = voice_mode.with_speech(endless())
    await anext(stream)
    await stream.aclose()
    assert closed.is_set()  # the agent is stopped, not left running


async def test_voice_chat_endpoint(api_mocks, monkeypatch, said):  # noqa: F811
    from research_assistant import config

    await run_job()
    monkeypatch.setenv("MCP_IN_PROCESS", "true")
    config.get_settings.cache_clear()
    llm = ScriptedChatModel(responder=chat_responder, log=[])
    monkeypatch.setattr(main, "stream_answer", functools.partial(runner.stream_answer, llm=llm, fast_llm=llm))
    api_mocks.route(host="test").pass_through()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        url = f"/research/{JOB}/chat/voice"
        assert (await client.post("/research/ffffffffffff/chat/voice", json={"message": "Hello?"})).status_code == 404
        r = await client.post(url, json={"message": "What accuracy on MNLI?"})
        events = [json.loads(line) for line in r.text.splitlines()]
        assert events[0] == {"type": "step", "tool": "search_full_text", "args": {"query": "MNLI accuracy", "source": 1}}
        reply = next(e["message"] for e in events if e["type"] == "done")
        assert "87.5" in reply["content"] and len(reply["steps"]) == 1
        assert "".join(e["delta"] for e in events if e["type"] == "text").strip() == reply["content"]
        assert said[0] == voice_mode.LOOKING and "87.5" in " ".join(said)
        assert chat.load_chat(JOB)["messages"][-1] == reply  # saved like any other answer
        assert prompts.CHAT_VOICE in system_text(llm.log[0]["messages"])

        async with main._chat_locks[JOB]:  # free again after the stream, and respected
            assert (await client.post(url, json={"message": "Again?"})).status_code == 409


async def test_warm_up(monkeypatch, said):
    loaded = asyncio.Event()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(voice, "get_model", lambda: loop.call_soon_threadsafe(loaded.set))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        monkeypatch.setattr(voice_mode, "missing_packages", lambda: True)
        r = await client.post("/voice/warmup")
        assert r.status_code == 503 and ".[voice]" in r.json()["detail"]
        monkeypatch.setattr(voice_mode, "missing_packages", lambda: False)
        assert (await client.post("/voice/warmup")).status_code == 202
        await asyncio.wait_for(loaded.wait(), 5)
    assert said == [voice_mode.LOOKING]
