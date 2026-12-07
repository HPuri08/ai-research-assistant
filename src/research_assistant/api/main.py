"""FastAPI backend: starts research jobs in the background and exposes progress, approval and results.

POST /research                 start a job            -> {job_id}
GET  /research/{id}            status, live events, approval request, metrics
POST /research/{id}/approve    approve / edit the paper selection
GET  /research/{id}/result     full JSON result
GET  /research/{id}/review.md  review as Markdown     GET /research/{id}/references.bib
GET  /research/{id}/chat       follow-up chat history
POST /research/{id}/chat       ask a follow-up question about a finished job
DELETE /research/{id}/chat     clear the chat
GET  /plots/{filename}         generated figures
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from research_assistant.agents.chat import clear_chat, load_chat
from research_assistant.agents.runner import (
    ask_about_job,
    initial_state,
    new_job_id,
    research_session,
    resume,
    save_outputs,
    stream_until_pause,
)
from research_assistant.config import get_settings
from research_assistant.errors import config_summary, describe_error

log = logging.getLogger(__name__)
app = FastAPI(title="AI Research Assistant", version="0.1.0")


class ResearchRequest(BaseModel):
    question: str = Field(min_length=10, max_length=500)
    max_papers: int = Field(6, ge=2, le=12)
    year_from: int | None = Field(None, ge=1990, le=2100)
    require_approval: bool = False


class ApprovalRequest(BaseModel):
    paper_ids: list[str] = Field(default_factory=list, description="Papers to analyse; empty = approve as proposed")


class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=2000)


@dataclass
class Job:
    id: str
    request: ResearchRequest
    status: str = "queued"  # queued | running | awaiting_approval | done | failed
    events: list[dict] = field(default_factory=list)
    interrupt: dict | None = None
    metrics: dict | None = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    approval: asyncio.Event = field(default_factory=asyncio.Event)
    decision: dict | None = None
    task: asyncio.Task | None = None


JOBS: dict[str, Job] = {}
_slots: asyncio.Semaphore | None = None


def _semaphore() -> asyncio.Semaphore:
    global _slots
    if _slots is None:
        _slots = asyncio.Semaphore(get_settings().max_concurrent_jobs)
    return _slots


async def run_job(job: Job) -> None:
    settings = get_settings()
    async with _semaphore():
        job.status = "running"
        try:
            async with research_session(in_process=settings.mcp_in_process) as graph:
                req = job.request
                result = await stream_until_pause(
                    graph, initial_state(req.question, req.max_papers, req.year_from, req.require_approval),
                    job.id, job.events.append,
                )
                while result["status"] == "awaiting_approval":
                    job.status, job.interrupt = "awaiting_approval", result["interrupt"]
                    job.approval.clear()
                    await asyncio.wait_for(job.approval.wait(), timeout=settings.approval_timeout_s)
                    job.status, job.interrupt = "running", None
                    result = await resume(graph, job.decision or {}, job.id, job.events.append)
                save_outputs(result["state"], job.id)
                job.metrics = result["state"].get("metrics")
                job.status = "done"
        except TimeoutError:
            job.status, job.error = "failed", "Approval timed out"
        except Exception as exc:
            log.error("job %s failed: %s", job.id, traceback.format_exc())
            job.status, job.error = "failed", describe_error(exc)


def _job(job_id: str) -> Job:
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[job_id]


def _job_file(job_id: str, name: str):
    path = get_settings().jobs_dir / job_id / name
    if not re.fullmatch(r"[a-f0-9]{12}", job_id) or not path.exists():
        raise HTTPException(404, "Not available (job unknown or not finished)")
    return path


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "jobs": len(JOBS), "config": config_summary()}


@app.post("/research", status_code=202)
async def start_research(req: ResearchRequest) -> dict:
    job = Job(id=new_job_id(), request=req)
    JOBS[job.id] = job
    job.task = asyncio.create_task(run_job(job))
    return {"job_id": job.id, "status": job.status}


def _finished_on_disk(job_id: str) -> dict | None:
    """Finished jobs are saved to disk, so they stay viewable after the API restarts."""
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        return None
    path = get_settings().jobs_dir / job_id / "result.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    events = result.get("events") or []
    return {
        "job_id": job_id, "question": result.get("question") or "", "status": "done",
        "events": events, "n_events": len(events), "interrupt": None,
        "metrics": result.get("metrics"), "error": None,
        "created_at": events[0]["ts"] if events else "",
    }


@app.get("/research")
async def list_jobs() -> list[dict]:
    jobs = {j.id: {"job_id": j.id, "question": j.request.question, "status": j.status, "created_at": j.created_at}
            for j in JOBS.values()}
    jobs_dir = get_settings().jobs_dir
    for path in jobs_dir.glob("*/result.json") if jobs_dir.exists() else []:
        if path.parent.name not in jobs and (saved := _finished_on_disk(path.parent.name)):
            jobs[saved["job_id"]] = {k: saved[k] for k in ("job_id", "question", "status", "created_at")}
    return sorted(jobs.values(), key=lambda j: j["created_at"], reverse=True)


@app.get("/research/{job_id}")
async def job_status(job_id: str, since: int = 0) -> dict:
    if job_id not in JOBS:
        saved = _finished_on_disk(job_id)
        if not saved:
            raise HTTPException(404, "Unknown job (unfinished jobs are lost when the API restarts)")
        saved["events"] = saved["events"][since:]
        saved.pop("created_at")
        return saved
    job = JOBS[job_id]
    return {
        "job_id": job.id, "question": job.request.question, "status": job.status,
        "events": job.events[since:], "n_events": len(job.events),
        "interrupt": job.interrupt, "metrics": job.metrics, "error": job.error,
    }


@app.post("/research/{job_id}/approve")
async def approve(job_id: str, body: ApprovalRequest) -> dict:
    job = _job(job_id)
    if job.status != "awaiting_approval":
        raise HTTPException(409, f"Job is {job.status}, not awaiting approval")
    job.decision = body.model_dump()
    job.approval.set()
    return {"job_id": job_id, "status": "resuming"}


@app.get("/research/{job_id}/result")
async def job_result(job_id: str) -> dict:
    return json.loads(_job_file(job_id, "result.json").read_text(encoding="utf-8"))


@app.get("/research/{job_id}/review.md", response_class=PlainTextResponse)
async def job_review(job_id: str) -> str:
    return _job_file(job_id, "review.md").read_text(encoding="utf-8")


@app.get("/research/{job_id}/references.bib", response_class=PlainTextResponse)
async def job_bibtex(job_id: str) -> str:
    return _job_file(job_id, "references.bib").read_text(encoding="utf-8")


_chat_locks: dict[str, asyncio.Lock] = {}


@app.get("/research/{job_id}/chat")
async def chat_history(job_id: str) -> dict:
    _job_file(job_id, "result.json")  # 404 unless the job finished
    return {"messages": load_chat(job_id)["messages"]}


@app.post("/research/{job_id}/chat")
async def chat(job_id: str, body: ChatRequest) -> dict:
    """Answer a follow-up question. Questions for one job are answered one at a time."""
    _job_file(job_id, "result.json")
    lock = _chat_locks.setdefault(job_id, asyncio.Lock())
    if lock.locked():
        raise HTTPException(409, "Still answering the previous question for this job")
    async with lock:
        try:
            return await ask_about_job(job_id, body.message, in_process=get_settings().mcp_in_process)
        except Exception as exc:
            log.error("chat for job %s failed: %s", job_id, traceback.format_exc())
            raise HTTPException(502, describe_error(exc)) from exc


@app.delete("/research/{job_id}/chat")
async def delete_chat(job_id: str) -> dict:
    _job_file(job_id, "result.json")
    clear_chat(job_id)
    return {"cleared": True}


@app.get("/plots/{filename}")
async def plot(filename: str) -> FileResponse:
    if not re.fullmatch(r"plot_[a-f0-9]{12}\.png", filename):
        raise HTTPException(400, "Invalid filename")
    path = get_settings().plots_dir / filename
    if not path.exists():
        raise HTTPException(404, "No such plot")
    return FileResponse(path, media_type="image/png")


def run() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run("research_assistant.api.main:app", host="0.0.0.0", port=8000)
