"""Follow-up chat ("Ask" tab): full-text lookups by source number, saved history, summarising, API endpoints."""

from __future__ import annotations

import functools

import httpx
import pytest
from fake_llm import ScriptedChatModel, tool_call
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from test_graph import LORA, PREFIX, QLORA, api_mocks, responder  # noqa: F401  (fixture re-export)

from research_assistant.agents import chat
from research_assistant.agents.graph import ResearchWorkflow
from research_assistant.agents.mcp_client import open_inmemory_tools
from research_assistant.agents.runner import initial_state, save_outputs, stream_until_pause

pytestmark = pytest.mark.asyncio
JOB = "0123456789ab"


def system_text(messages) -> str:
    return next((m.content for m in messages if isinstance(m, SystemMessage)), "")


async def run_job(job_id: str = JOB) -> dict:
    """A real finished job: LoRA read in full (PDF + LaTeX), the other two from their abstracts."""
    async with open_inmemory_tools() as tools:
        graph = ResearchWorkflow(tools, ScriptedChatModel(responder=responder)).build()
        result = await stream_until_pause(graph, initial_state("Compare PEFT methods", max_papers=4), job_id)
    save_outputs(result["state"], job_id)
    return result["state"]


def chat_responder(messages, tools):
    """Look something up first, then answer from what the tools returned."""
    results = [m for m in messages if isinstance(m, ToolMessage)]
    question = [m for m in messages if m.type == "human"][-1].content
    if "equations" in question and not results:
        return tool_call("get_equations", {"source": 1})
    if "source 9" in question and not results:
        return tool_call("read_section", {"source": 9, "section": "method"})
    if not results:
        return tool_call("search_full_text", {"query": "MNLI accuracy", "source": 1})
    return AIMessage(content=f"From the paper [1]: {results[-1].content}")


async def test_chat_looks_up_full_text_and_saves_history(api_mocks):  # noqa: F811
    await run_job()
    llm = ScriptedChatModel(responder=chat_responder, log=[])
    async with open_inmemory_tools() as tools:
        reply = await chat.ask(JOB, "What accuracy does LoRA reach on MNLI?", tools, llm)
        assert "accuracy of 87.5 on MNLI" in reply["content"]  # found in the PDF text, not in the summary
        assert reply["content"].count("[1] section '3 Experiments'") == 1
        assert reply["steps"] == [{"tool": "search_full_text", "args": {"query": "MNLI accuracy", "source": 1}}]

        eqs = await chat.ask(JOB, "Show the equations of [1]", tools, llm)
        assert r"h = W_0 x + \Delta W x = W_0 x + B A x" in eqs["content"]  # from the LaTeX source, not the PDF

        bad = await chat.ask(JOB, "What does source 9 say?", tools, llm)
        assert "There is no source [9]. Valid sources are [1]-[3]." in bad["content"]

    # the agent knows the job: sources by number, abstract-only papers flagged, ids replaced by [n]
    system = system_text(llm.log[0]["messages"])
    assert "[1] LoRA" in system and "ABSTRACT ONLY" in system
    assert LORA not in system and QLORA not in system

    saved = chat.load_chat(JOB)["messages"]
    assert [m["role"] for m in saved] == ["user", "assistant"] * 3
    # earlier turns are sent back as history on the next question
    assert any(m.type == "ai" and "87.5" in m.content for m in llm.log[-1]["messages"])


async def test_paper_reference_numbers_in_lookups_are_not_citations():
    """Passages keep the paper's own references ('as in [26, 32]'); the agent must not see them as sources."""
    class FakeTools:
        async def call(self, server, tool, args):
            text = "Collisions get a negative reward, as in [26, 32] and [9]."
            if tool == "get_paper_section":
                return {"found": True, "text": f"## Method\n{text}"}
            return {"passages": [{"paper_id": LORA, "section": "Related work", "score": 0.9, "text": text}]}

    search, section, *_ = chat.make_tools(FakeTools(), {"selected": [{"paper_id": LORA}], "analyses": []})
    for out in (await search.ainvoke({"query": "reward"}), await section.ainvoke({"source": 1, "section": "method"})):
        assert "as in (ref. 26, 32) and (ref. 9)" in out and "[26" not in out and "[9]" not in out
    assert (await search.ainvoke({"query": "reward"})).startswith("[1] section 'Related work'")  # ours stay [n]


async def test_long_chats_are_summarised(api_mocks):  # noqa: F811
    await run_job()
    chat.save_chat(JOB, {"summary": "", "summarized": 0, "messages": [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}", "ts": "t"} for i in range(14)]})

    def responder_with_summary(messages, tools):
        if system_text(messages).startswith("Summarise the earlier part"):
            return AIMessage(content="The user asked about LoRA's rank and MNLI results.")
        return AIMessage(content="Answer.")

    llm = ScriptedChatModel(responder=responder_with_summary, log=[])
    async with open_inmemory_tools() as tools:
        await chat.ask(JOB, "And QLoRA?", tools, llm)

    saved = chat.load_chat(JOB)
    assert saved["summary"] == "The user asked about LoRA's rank and MNLI results."
    assert saved["summarized"] == 8 and len(saved["messages"]) == 16  # the full history is still kept for the UI
    summarizer_input = llm.log[0]["messages"][-1].content
    assert "turn 0" in summarizer_input and "turn 7" in summarizer_input and "turn 8" not in summarizer_input
    agent_call = llm.log[1]["messages"]
    assert "SUMMARY OF THE EARLIER CONVERSATION:\nThe user asked about LoRA" in system_text(agent_call)
    assert [m.content for m in agent_call if m.type in ("human", "ai")][:2] == ["turn 8", "turn 9"]


async def test_endless_lookups_end_with_a_helpful_answer(api_mocks):  # noqa: F811
    await run_job()
    llm = ScriptedChatModel(responder=lambda messages, tools: tool_call("get_paper_analysis", {"source": 1}))
    async with open_inmemory_tools() as tools:
        reply = await chat.ask(JOB, "Tell me everything", tools, llm)
    assert reply["content"].startswith("I needed too many lookups")
    assert len(chat.load_chat(JOB)["messages"]) == 2


async def test_chat_api(api_mocks, monkeypatch):  # noqa: F811
    from research_assistant import config
    from research_assistant.agents import runner
    from research_assistant.api import main

    await run_job()
    monkeypatch.setenv("MCP_IN_PROCESS", "true")
    config.get_settings.cache_clear()
    llm = ScriptedChatModel(responder=chat_responder)
    monkeypatch.setattr(main, "ask_about_job", functools.partial(runner.ask_about_job, llm=llm, fast_llm=llm))
    api_mocks.route(host="test").pass_through()

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get(f"/research/{JOB}/chat")).json() == {"messages": []}
        assert (await client.post(f"/research/{JOB}/chat", json={"message": "?"})).status_code == 422
        assert (await client.post("/research/ffffffffffff/chat", json={"message": "Hello?"})).status_code == 404
        assert (await client.get("/research/..%2F..%2Fetc/chat")).status_code == 404

        r = await client.post(f"/research/{JOB}/chat", json={"message": "What accuracy on MNLI?"})
        assert r.status_code == 200 and "87.5" in r.json()["content"]
        history = (await client.get(f"/research/{JOB}/chat")).json()["messages"]
        assert [m["role"] for m in history] == ["user", "assistant"]

        assert (await client.delete(f"/research/{JOB}/chat")).json() == {"cleared": True}
        assert (await client.get(f"/research/{JOB}/chat")).json() == {"messages": []}
