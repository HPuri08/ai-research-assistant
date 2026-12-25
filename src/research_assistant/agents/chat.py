"""Follow-up chat about a finished research job (the UI's "Ask" tab).

The agent does not need the papers in its prompt. It starts from a compact view of the job (sources,
analyses, critique and the review) and looks details up in the papers' full text, which paper_reader
already indexed in Chroma during the run. Sources are referred to by their review number [n].

History is stored per job in data/jobs/<id>/chat.json. When it grows long, older turns are folded into
a running summary, so a conversation can go on far longer than one context window.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langgraph.errors import GraphRecursionError

from research_assistant.agents import prompts
from research_assistant.agents.graph import compact_analysis, to_source_numbers
from research_assistant.agents.llm import message_text
from research_assistant.agents.mcp_client import ResearchTools, ToolCallError
from research_assistant.analysis import neutralize_citations
from research_assistant.config import get_settings

MAX_RECENT = 12  # messages the agent sees word for word; older ones are summarised
KEEP_AFTER_SUMMARY = 6  # messages kept word for word right after summarising
MAX_REVIEW_CHARS = 20_000
PASSAGE_CHARS = 900


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------- storage

def chat_path(job_id: str) -> Path:
    return get_settings().jobs_dir / job_id / "chat.json"


def load_chat(job_id: str) -> dict:
    path = chat_path(job_id)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"messages": [], "summary": "", "summarized": 0}


def save_chat(job_id: str, chat: dict) -> None:
    path = chat_path(job_id)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(chat, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def clear_chat(job_id: str) -> None:
    chat_path(job_id).unlink(missing_ok=True)


def load_result(job_id: str) -> dict:
    path = get_settings().jobs_dir / job_id / "result.json"
    if not path.exists():
        raise FileNotFoundError(f"Job {job_id} has no saved result yet")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- context and tools

def job_context(result: dict) -> str:
    """What the agent knows without looking anything up."""
    papers = result.get("selected") or []
    number = {p["paper_id"]: i for i, p in enumerate(papers, 1)}
    analyses = {a["paper_id"]: a for a in result.get("analyses") or []}
    sources = []
    for p in papers:
        a = analyses.get(p["paper_id"], {})
        evidence = {"full_text": "full text", "abstract_only": "ABSTRACT ONLY"}.get(a.get("evidence_level"), "not analysed")
        sources.append(f"[{number[p['paper_id']]}] {p['title']} ({p.get('year') or 'n.d.'}) — {p.get('venue') or 'arXiv'}"
                       f" — read from: {evidence} — approach: {a.get('approach_category', '?')}")
    critique = result.get("critique") or {}
    review = (result.get("review") or "").split("\n## References", 1)[0]
    return (
        f"RESEARCH QUESTION: {result.get('question', '')}\n\n"
        f"SOURCES:\n" + "\n".join(sources) + "\n\n"
        f"PAPER ANALYSES (summaries):\n"
        f"{json.dumps(to_source_numbers([compact_analysis(a) for a in analyses.values()], number), ensure_ascii=False)}\n\n"
        f"CRITICAL REVIEW:\n{json.dumps(to_source_numbers(critique, number), ensure_ascii=False)}\n\n"
        f"THE REVIEW YOU WROTE:\n{to_source_numbers(review[:MAX_REVIEW_CHARS], {})}"
    )


def make_tools(tools: ResearchTools, result: dict) -> list[BaseTool]:
    """Lookup tools that speak in source numbers and only see this job's papers.

    Paper text keeps the paper's own reference numbers ("as in [26, 32]"). They are rewritten to
    "(ref. 26, 32)" so the agent can't mistake them for the review's sources [1]-[n].
    """
    papers = result.get("selected") or []
    ids = [p["paper_id"] for p in papers]
    analyses = {a["paper_id"]: a for a in result.get("analyses") or []}
    number = {pid: i for i, pid in enumerate(ids, 1)}

    def paper_id(source: int) -> str:
        if not 1 <= source <= len(ids):
            raise ValueError(f"There is no source [{source}]. Valid sources are [1]-[{len(ids)}].")
        return ids[source - 1]

    @tool
    async def search_full_text(query: str, source: int | None = None) -> str:
        """Semantic search over the full text of the review's papers. Returns the most relevant passages
        with their source number and section. Give `source` to search a single paper."""
        try:
            pids = [paper_id(source)] if source else ids
            hits = await tools.call("paper_reader", "search_paper", {"query": query, "paper_ids": pids, "k": 6})
        except (ValueError, ToolCallError) as exc:
            return f"Error: {exc}"
        passages = hits.get("passages") or []
        if not passages:
            return "No passages found. The paper text may not be indexed; fall back to the analyses."
        return "\n\n".join(f"[{number.get(h['paper_id'], '?')}] section '{h['section']}' (relevance {h['score']}):\n"
                           f"{neutralize_citations(h['text'][:PASSAGE_CHARS])}" for h in passages)

    @tool
    async def read_section(source: int, section: str) -> str:
        """Read a whole section of one paper, matched by (part of) its title, e.g. 'experiments' or 'method'.
        If nothing matches, the list of available section titles is returned."""
        try:
            res = await tools.call("paper_reader", "get_paper_section",
                                   {"paper_id": paper_id(source), "section": section, "max_chars": 6000})
        except (ValueError, ToolCallError) as exc:
            return f"Error: {exc}"
        if not res.get("found"):
            return f"No section matching '{section}'. Available sections: {res.get('available_sections')}"
        return neutralize_citations(res["text"]) + ("\n(truncated)" if res.get("truncated") else "")

    @tool
    async def get_equations(source: int) -> str:
        """The paper's equations in LaTeX, each with the sentence that introduces it (arXiv papers only)."""
        try:
            res = await tools.call("paper_reader", "get_equations", {"paper_id": paper_id(source), "max_equations": 20})
        except (ValueError, ToolCallError) as exc:
            return f"Error: {exc}"
        eqs = res.get("equations") or []
        if not eqs:
            return "No equations available (only extracted from arXiv LaTeX sources)."
        return "\n".join(f"- {e['latex']}   (context: {neutralize_citations(e.get('context', '')[:200])})" for e in eqs)

    @tool
    def get_paper_analysis(source: int) -> str:
        """The full structured analysis of one paper, including every extracted result with its evidence quote."""
        try:
            a = analyses.get(paper_id(source))
        except ValueError as exc:
            return f"Error: {exc}"
        return json.dumps(to_source_numbers(a, number), ensure_ascii=False) if a else "This paper was not analysed."

    return [search_full_text, read_section, get_equations, get_paper_analysis]


# ---------------------------------------------------------------------------- asking

def _as_messages(stored: list[dict]) -> list[BaseMessage]:
    return [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]) for m in stored]


async def _compact_history(chat: dict, fast_llm: BaseChatModel) -> None:
    """Fold older turns into the running summary once the recent part gets long."""
    recent = len(chat["messages"]) - chat["summarized"]
    if recent <= MAX_RECENT:
        return
    cut = len(chat["messages"]) - KEEP_AFTER_SUMMARY  # even: messages come in user/assistant pairs
    old = chat["messages"][chat["summarized"]:cut]
    transcript = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in old)
    response = await fast_llm.ainvoke([
        SystemMessage(prompts.CHAT_SUMMARY),
        HumanMessage(f"Existing summary:\n{chat['summary'] or '(none)'}\n\nConversation to add:\n{transcript}"),
    ])
    chat["summary"], chat["summarized"] = message_text(response).strip(), cut


async def ask(job_id: str, question: str, tools: ResearchTools, llm: BaseChatModel,
              fast_llm: BaseChatModel | None = None) -> dict:
    """Answer one follow-up question, save both turns, and return the assistant's message."""
    reply: dict = {}
    async for event in ask_stream(job_id, question, tools, llm, fast_llm):
        if event["type"] == "done":
            reply = event["message"]
    return reply


async def ask_stream(job_id: str, question: str, tools: ResearchTools, llm: BaseChatModel,
                     fast_llm: BaseChatModel | None = None, voice: bool = False) -> AsyncIterator[dict]:
    """Like ask(), but reports progress as it happens:

    {"type": "step", "tool", "args"}   a lookup starts
    {"type": "text", "delta"}          the next piece of the answer
    {"type": "reset"}                  the text so far was only a remark before a lookup: discard it
    {"type": "done", "message"}        the saved assistant message
    """
    result = load_result(job_id)
    chat = load_chat(job_id)
    await _compact_history(chat, fast_llm or llm)

    system = prompts.CHAT.format(n_sources=len(result.get("selected") or [])) + "\n\n" + job_context(result)
    if voice:
        system += prompts.CHAT_VOICE
    if chat["summary"]:
        system += f"\n\nSUMMARY OF THE EARLIER CONVERSATION:\n{chat['summary']}"
    agent = create_agent(llm, make_tools(tools, result), system_prompt=system, name="chat")
    history = _as_messages(chat["messages"][chat["summarized"]:])

    steps: list[dict[str, Any]] = []
    answer = ""
    try:
        written = False
        async for mode, data in agent.astream({"messages": [*history, HumanMessage(question)]},
                                              config={"recursion_limit": 16}, stream_mode=["messages", "updates"]):
            if mode == "messages":  # pieces of a message, as the model writes it
                piece = data[0]
                if isinstance(piece, AIMessage) and (delta := message_text(piece)):
                    written = True
                    yield {"type": "text", "delta": delta}
                continue
            for update in data.values():  # finished messages
                for m in (update or {}).get("messages", []):
                    if not isinstance(m, AIMessage):
                        continue
                    answer = message_text(m).strip()
                    if m.tool_calls and written:
                        written = False
                        yield {"type": "reset"}
                    for call in m.tool_calls:
                        steps.append({"tool": call["name"], "args": call["args"]})
                        yield {"type": "step", **steps[-1]}
        answer = answer or "I could not produce an answer."
    except GraphRecursionError:
        steps = []
        answer = ("I needed too many lookups to answer that. Try a narrower question, e.g. about one paper "
                  "or one aspect.")

    reply = {"role": "assistant", "content": answer, "ts": _now(), "steps": steps}
    chat["messages"] += [{"role": "user", "content": question, "ts": _now()}, reply]
    save_chat(job_id, chat)
    yield {"type": "done", "message": reply}
