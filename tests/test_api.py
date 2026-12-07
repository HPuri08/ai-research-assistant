"""API lifecycle: start job -> approval pause -> approve -> results, review, BibTeX and plots."""

from __future__ import annotations

import asyncio
import functools

import httpx
import pytest
from fake_llm import ScriptedChatModel
from test_graph import LORA, PREFIX, api_mocks, responder  # noqa: F401  (fixture re-export)

pytestmark = pytest.mark.asyncio


async def _wait_for(client, job_id, wanted, timeout=60):
    for _ in range(int(timeout / 0.2)):
        status = (await client.get(f"/research/{job_id}")).json()
        if status["status"] in wanted:
            return status
        assert status["status"] != "failed", status["error"]
        await asyncio.sleep(0.2)
    raise TimeoutError(status)


async def test_job_lifecycle(api_mocks, monkeypatch):  # noqa: F811
    from research_assistant import config
    from research_assistant.agents import runner
    from research_assistant.api import main

    monkeypatch.setenv("MCP_IN_PROCESS", "true")
    config.get_settings.cache_clear()
    llm = ScriptedChatModel(responder=responder)
    monkeypatch.setattr(main, "research_session", functools.partial(runner.research_session, llm=llm, fast_llm=llm))
    monkeypatch.setattr(main, "_slots", None)
    api_mocks.route(host="test").pass_through()

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        bad = await client.post("/research", json={"question": "short"})
        assert bad.status_code == 422

        r = await client.post("/research", json={"question": "Compare parameter-efficient fine-tuning methods",
                                                 "max_papers": 4, "require_approval": True})
        assert r.status_code == 202
        job_id = r.json()["job_id"]

        waiting = await _wait_for(client, job_id, {"awaiting_approval"})
        assert len(waiting["interrupt"]["selected"]) == 3
        assert (await client.get(f"/research/{job_id}/review.md")).status_code == 404  # not finished yet

        assert (await client.post(f"/research/{job_id}/approve", json={"paper_ids": [LORA, PREFIX]})).status_code == 200
        done = await _wait_for(client, job_id, {"done"})
        # Only 2 sources now, but the scripted writer keeps citing [3]: after the single allowed
        # revision the run finishes and reports the problem instead of hiding it.
        assert done["metrics"]["n_papers"] == 2 and done["metrics"]["revisions"] == 1
        assert done["metrics"]["citation_validity"] is False
        assert (await client.post(f"/research/{job_id}/approve", json={})).status_code == 409

        since = (await client.get(f"/research/{job_id}?since=3")).json()
        assert len(since["events"]) == since["n_events"] - 3

        result = (await client.get(f"/research/{job_id}/result")).json()
        assert result["citation_check"]["invalid_citations"] == [3]
        assert [p["paper_id"] for p in result["selected"]] == [LORA, PREFIX]
        review = (await client.get(f"/research/{job_id}/review.md")).text
        assert review.startswith("# Literature Review") and "## References" in review
        bib = (await client.get(f"/research/{job_id}/references.bib")).text
        assert bib.count("@article") == 2

        png = await client.get(f"/plots/{result['figures'][0]['filename']}")
        assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
        assert (await client.get("/plots/..%2F..%2Fetc%2Fpasswd")).status_code in (400, 404)
        assert (await client.get("/research")).json()[0]["job_id"] == job_id


async def test_finished_jobs_survive_api_restart(tmp_path):
    from research_assistant.agents.runner import save_outputs
    from research_assistant.api import main

    state = {"question": "Ünïcode quéstion — tested", "review": "# Review\n", "metrics": {"n_papers": 2},
             "events": [{"node": "planner", "message": "ok", "ts": "2026-11-17T10:00:00+00:00"}]}
    save_outputs(state, "abcdef123456")
    main.JOBS.clear()  # what an API restart does to in-memory jobs

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        status = (await client.get("/research/abcdef123456")).json()
        assert status["status"] == "done" and status["metrics"] == {"n_papers": 2}
        assert status["question"] == "Ünïcode quéstion — tested"
        assert (await client.get("/research")).json()[0]["job_id"] == "abcdef123456"
        assert (await client.get("/research/abcdef123456/review.md")).text == "# Review\n"
        missing = await client.get("/research/000000000000")
        assert missing.status_code == 404 and "restarts" in missing.json()["detail"]
