"""End-to-end test of the multi-agent graph: real MCP servers (in-memory), mocked HTTP, scripted LLM."""

from __future__ import annotations

import re

import pytest
from conftest import LORA_ID, PREFIX_ID, QLORA_ID, make_latex_bundle, make_pdf
from fake_llm import ScriptedChatModel, tool_call
from httpx import Response
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from research_assistant.agents.graph import ResearchWorkflow
from research_assistant.agents.mcp_client import open_inmemory_tools
from research_assistant.agents.runner import initial_state, resume, save_outputs, stream_until_pause

pytestmark = pytest.mark.asyncio

LORA, PREFIX, QLORA = f"arxiv:{LORA_ID}", f"arxiv:{PREFIX_ID}", f"arxiv:{QLORA_ID}"


def responder(messages, tools):
    system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
    human = "\n".join(m.content for m in messages if m.type == "human")
    used_tools = [m for m in messages if isinstance(m, ToolMessage)]

    if "ResearchPlan" in tools:
        return tool_call("ResearchPlan", {
            "restated_question": "How do parameter-efficient fine-tuning methods compare?",
            "sub_questions": ["Which methods exist?", "How do they compare on GLUE?"],
            "search_queries": ["low-rank adaptation language models", "prefix tuning", "quantized fine-tuning"],
            "inclusion_criteria": ["Proposes a PEFT method"],
        })
    if "PaperSelection" in tools:
        if not used_tools:  # behave like a real agent: explore the citation graph once
            return tool_call("get_citing_papers", {"paper_id": LORA, "limit": 5})
        return tool_call("PaperSelection", {"papers": [
            {"paper_id": LORA, "role": "seminal", "reason": "Introduces LoRA."},
            {"paper_id": QLORA, "role": "recent_advance", "reason": "Found via citations."},
            {"paper_id": PREFIX, "role": "alternative_approach", "reason": "Different PEFT family."},
            {"paper_id": "arxiv:9999.99999", "role": "survey", "reason": "Hallucinated id."},
        ], "coverage_notes": "ok"})
    if "PaperAnalysis" in tools:
        pid = re.search(r"paper_id: (\S+)", human).group(1)
        is_lora = pid == LORA
        return tool_call("PaperAnalysis", {
            "paper_id": pid, "title": "ignored", "problem": "Full fine-tuning is expensive.",
            "approach_category": "low-rank adaptation" if pid != PREFIX else "prompt-based tuning",
            "methodology": "Trainable low-rank matrices." if is_lora else "Other method.",
            "key_contributions": ["c1"], "key_equations": ["h = W_0 x + B A x"] if is_lora else [],
            "datasets": ["GLUE (MNLI)"], "metrics": ["accuracy"], "baselines": ["full fine-tuning"],
            "results": [{
                "dataset": "MNLI", "metric": "Accuracy", "value": 87.5 if is_lora else 86.1,
                "method": "LoRA" if is_lora else "Other", "is_proposed_method": True, "higher_is_better": True,
                "evidence": "LoRA achieves an accuracy of 87.5 on MNLI" if is_lora else "invented sentence nobody wrote here",
            }] if pid != PREFIX else [],
            "limitations": ["Only tested on English."],
        })
    if "CodeReport" in tools:
        if not used_tools:
            return tool_call("read_repo_readme", {"repo": "someone/lora-reimpl"})
        pid = re.search(r"paper_id: (\S+)", human).group(1)
        return tool_call("CodeReport", {"paper_id": pid, "code_available": False, "confidence": "none",
                                        "evidence": "Candidates are LoRA repos, not this paper.",
                                        "other_implementations": ["someone/lora-reimpl"]})
    if "Critique" in tools:
        return tool_call("Critique", {
            "research_gaps": [{"gap": "No evaluation beyond English GLUE", "evidence": f"{LORA} and {QLORA} only use MNLI",
                               "paper_ids": [LORA, QLORA], "suggested_direction": "Multilingual benchmarks"}],
            "limitations": [{"paper_id": PREFIX, "limitation": "Abstract-only evidence", "severity": "moderate"}],
            "reproducibility_summary": "Only LoRA has official code.", "future_directions": ["Multilingual PEFT"],
        })
    if "Literature Review agent" in system:
        fixed = "previous draft cited sources that do not exist" in human
        bad = "" if fixed else " Some claim a big gain [7]."
        return AIMessage(content=(
            "## Introduction\nLoRA [1] freezes weights; QLoRA [2] quantizes; prefix tuning [3] learns prompts." + bad +
            "\n\n## Methodology Comparison\n[[COMPARISON_TABLE]]\n\n## Experimental Results\nOn MNLI LoRA reaches 87.5 [1].\n"
            "[[FIGURE:1]]\n\n## References\n[1] should be removed"
        ))
    raise AssertionError(f"Unexpected LLM call with tools={tools}")


@pytest.fixture
def api_mocks(mock_apis):
    # Only LoRA has a PDF + LaTeX source; the others fall back to abstract-only evidence.
    def pdf(request):
        return Response(200, content=make_pdf()) if LORA_ID in str(request.url) else Response(404)

    def src(request):
        return Response(200, content=make_latex_bundle()) if LORA_ID in str(request.url) else Response(404)

    mock_apis.get(url__regex=r"https://arxiv\.org/pdf/.*").mock(side_effect=pdf)
    mock_apis.get(url__regex=r"https://arxiv\.org/e-print/.*").mock(side_effect=src)
    return mock_apis


async def test_full_pipeline(api_mocks):
    llm = ScriptedChatModel(responder=responder)
    async with open_inmemory_tools() as tools:
        graph = ResearchWorkflow(tools, llm).build()
        events = []
        result = await stream_until_pause(graph, initial_state("Compare PEFT methods", max_papers=4), "t1", events.append)

    assert result["status"] == "done"
    state = result["state"]
    nodes = {e["node"] for e in events}
    assert nodes >= {"planner", "search", "researcher", "analyst", "github_agent", "compare", "critic", "writer", "verify"}

    # Researcher: used a tool, hallucinated id dropped, cited-paper found through the citation graph kept
    assert [p["paper_id"] for p in state["selected"]] == [LORA, QLORA, PREFIX]
    assert any("9999.99999" in e for e in state["errors"])

    # Analysis: full text for LoRA, abstract-only for the others, grounding catches the invented quote
    levels = {a["paper_id"]: a["evidence_level"] for a in state["analyses"]}
    assert levels == {LORA: "full_text", QLORA: "abstract_only", PREFIX: "abstract_only"}
    grounding = {g["paper_id"]: g["grounding_rate"] for g in state["grounding"]}
    assert grounding == {LORA: 1.0, QLORA: 0.0}  # the invented QLoRA quote is caught

    # GitHub agent: deterministic path for LoRA, agent path (with a real tool call) for Prefix-Tuning
    reports = {r["paper_id"]: r for r in state["code_reports"]}
    assert reports[LORA]["official_repo"] == "microsoft/LoRA" and reports[LORA]["confidence"] == "high"
    assert reports[LORA]["reproducibility_score"] >= 70
    assert reports[PREFIX]["code_available"] is False

    # Comparison + plots
    assert state["result_groups"][0]["n_papers"] == 2
    assert state["figures"][0]["filename"].endswith(".png")

    # Writer + verification loop: invalid [7] triggered exactly one revision
    review = state["review"]
    assert state["metrics"]["revisions"] == 1 and state["citation_check"]["valid"]
    assert "[7]" not in review and "should be removed" not in review
    assert "| Paper | Approach |" in review
    assert re.search(r"!\[Figure 1: .*\]\(plots/plot_\w+\.png\)", review)
    assert "## References\n\n[1] Hu, E. J." in review
    assert state["metrics"]["citation_coverage"] == 1.0
    assert state["metrics"]["n_with_code"] == 1

    out = save_outputs(state, "t1")
    assert (out / "review.md").exists() and (out / "references.bib").read_text().count("@article") == 3
    assert list((out / "plots").glob("*.png"))


async def test_paper_reference_numbers_are_not_citations(api_mocks):
    """Regression: a paper's own reference number ('Environment in [23]', copied into a dataset name) ends up in
    the generated comparison table. It must not fail the citation check or trigger a pointless rewrite."""
    writer_inputs = []

    def responder_with_foreign_ref(messages, tools):
        system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
        if "Literature Review agent" in system:
            writer_inputs.append("\n".join(m.content for m in messages if m.type == "human"))
            return AIMessage(content="## Introduction\nLoRA [1], QLoRA [2] and prefix tuning [3] are compared."
                                     "\n\n## Methodology Comparison\n[[COMPARISON_TABLE]]")
        reply = responder(messages, tools)
        if "PaperAnalysis" in tools:
            reply.tool_calls[0]["args"]["datasets"].append("Environment in [23]")
        return reply

    async with open_inmemory_tools() as tools:
        graph = ResearchWorkflow(tools, ScriptedChatModel(responder=responder_with_foreign_ref)).build()
        result = await stream_until_pause(graph, initial_state("Compare PEFT methods", max_papers=4), "t3")

    state = result["state"]
    assert state["citation_check"]["valid"] and state["citation_check"]["invalid_citations"] == []
    assert state["metrics"]["revisions"] == 0 and len(writer_inputs) == 1  # no rewrite
    assert "Environment in (ref. 23)" in state["review"] and "[23]" not in state["review"]  # shown, not as a citation
    assert "(ref. 23)" in writer_inputs[0] and "[23]" not in writer_inputs[0]  # writer never sees it as a citation


async def test_verify_checks_only_the_writers_draft():
    """Text inserted after writing (table, figure captions, references) can't be fixed by a rewrite, so it isn't checked."""
    workflow = ResearchWorkflow(tools=None, llm=ScriptedChatModel(responder=responder))
    state = {"selected": [{"paper_id": LORA}, {"paper_id": PREFIX}],
             "draft": "LoRA [1] and prefix tuning [2].",
             "review": "LoRA [1] and prefix tuning [2].\n\n| Paper | Datasets |\n|---|---|\n| LoRA | Environment in [23] |"}
    out = await workflow.verify(state)
    assert out["citation_check"]["valid"] and out["metrics"]["citation_coverage"] == 1.0
    assert workflow.after_verify(out) == "__end__"

    out = await workflow.verify(state | {"draft": "LoRA [1] beats everything [7]."})
    assert out["citation_check"]["invalid_citations"] == [7]  # the writer's own mistakes are still caught
    assert workflow.after_verify(out | {"revisions": 0}) == "write_review"


async def test_human_approval_interrupt(api_mocks):
    llm = ScriptedChatModel(responder=responder)
    async with open_inmemory_tools() as tools:
        graph = ResearchWorkflow(tools, llm).build()
        first = await stream_until_pause(graph, initial_state("PEFT", max_papers=4, require_approval=True), "t2")
        assert first["status"] == "awaiting_approval"
        assert [p["paper_id"] for p in first["interrupt"]["selected"]] == [LORA, QLORA, PREFIX]
        assert not first["state"].get("analyses")  # nothing analysed before approval

        final = await resume(graph, {"paper_ids": [PREFIX, LORA]}, "t2")
    assert final["status"] == "done"
    assert [p["paper_id"] for p in final["state"]["selected"]] == [PREFIX, LORA]
    assert {a["paper_id"] for a in final["state"]["analyses"]} == {PREFIX, LORA}
