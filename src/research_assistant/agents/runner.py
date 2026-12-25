"""Runs the research graph: streaming progress, pausing for human approval, saving outputs."""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.types import Command

from research_assistant.agents.chat import ask, ask_stream
from research_assistant.agents.graph import ResearchWorkflow
from research_assistant.agents.llm import get_llm
from research_assistant.agents.mcp_client import open_inmemory_tools, open_research_tools
from research_assistant.config import get_settings

OnUpdate = Callable[[dict], Awaitable[None] | None]

RESULT_KEYS = ("question", "plan", "candidates", "selected", "analyses", "code_reports", "comparison",
               "result_groups", "figures", "critique", "references", "review", "citation_check", "metrics",
               "grounding", "events", "errors")


def open_tools(in_process: bool = False):
    """Sessions to the MCP servers: in this process, or over HTTP/stdio to `ra-servers`."""
    return open_inmemory_tools() if in_process else open_research_tools()


@asynccontextmanager
async def research_session(in_process: bool = False, llm=None, fast_llm=None):
    """Yield a compiled graph wired to the MCP servers."""
    async with open_tools(in_process) as tools:
        workflow = ResearchWorkflow(tools, llm or get_llm("main"), fast_llm or get_llm("fast"))
        yield workflow.build()


async def ask_about_job(job_id: str, question: str, in_process: bool = False, llm=None, fast_llm=None) -> dict:
    """Answer a follow-up question about a finished job (see agents/chat.py)."""
    async with open_tools(in_process) as tools:
        return await ask(job_id, question, tools, llm or get_llm("main"), fast_llm or get_llm("fast"))


async def stream_answer(job_id: str, question: str, in_process: bool = False, llm=None, fast_llm=None,
                        voice: bool = False) -> AsyncIterator[dict]:
    """Like ask_about_job, but yields the events of agents/chat.py's ask_stream."""
    async with open_tools(in_process) as tools:
        async for event in ask_stream(job_id, question, tools, llm or get_llm("main"), fast_llm or get_llm("fast"), voice):
            yield event


async def stream_until_pause(graph, payload: Any, thread_id: str, on_update: OnUpdate | None = None,
                             callbacks: list | None = None) -> dict:
    """Run until the graph finishes or hits interrupt(). Returns {'status', 'interrupt', 'state'}."""
    settings = get_settings()
    config = {"configurable": {"thread_id": thread_id}, "max_concurrency": settings.max_concurrency,
              "recursion_limit": 60, "callbacks": callbacks or []}
    async for update in graph.astream(payload, config, stream_mode="updates"):
        if on_update:
            for node, values in update.items():
                if node == "__interrupt__" or not isinstance(values, dict):
                    continue
                for ev in values.get("events", []):
                    res = on_update(ev)
                    if hasattr(res, "__await__"):
                        await res
    snapshot = await graph.aget_state(config)
    if snapshot.interrupts:
        return {"status": "awaiting_approval", "interrupt": snapshot.interrupts[0].value, "state": snapshot.values}
    return {"status": "done", "interrupt": None, "state": snapshot.values}


async def resume(graph, decision: dict, thread_id: str, on_update: OnUpdate | None = None) -> dict:
    return await stream_until_pause(graph, Command(resume=decision), thread_id, on_update)


def initial_state(question: str, max_papers: int | None = None, year_from: int | None = None,
                  require_approval: bool = False) -> dict:
    return {"question": question, "max_papers": max_papers or get_settings().max_papers,
            "year_from": year_from, "require_approval": require_approval}


def save_outputs(state: dict, job_id: str) -> Path:
    """Write review.md (with figures), references.bib and result.json to data/jobs/<job_id>/."""
    settings = get_settings()
    out = settings.jobs_dir / job_id
    (out / "plots").mkdir(parents=True, exist_ok=True)
    for fig in state.get("figures", []):
        src = Path(fig["path"])
        if src.exists():
            shutil.copy(src, out / "plots" / src.name)
    (out / "review.md").write_text(state.get("review", ""), encoding="utf-8")
    (out / "references.bib").write_text((state.get("references") or {}).get("bibtex", ""), encoding="utf-8")
    result = {k: state.get(k) for k in RESULT_KEYS}
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]
