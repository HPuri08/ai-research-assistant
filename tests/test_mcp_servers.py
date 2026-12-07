"""Exercise every MCP server through a real MCP client session (in-memory transport)."""

from __future__ import annotations

import json

import pytest
from conftest import LORA_ID, PREFIX_ID, structured
from mcp.shared.memory import create_connected_server_and_client_session as connect

from research_assistant.models import ExtractedResult, PaperAnalysis

pytestmark = pytest.mark.asyncio


async def test_all_servers_list_tools():
    from research_assistant.mcp_servers import (
        citation_tool,
        comparison_tool,
        github_tool,
        paper_reader,
        paper_search,
        plot_tool,
    )
    expected = {
        paper_search: {"search_papers", "get_paper"},
        paper_reader: {"ingest_paper", "search_paper", "get_paper_section", "get_equations", "list_ingested_papers"},
        citation_tool: {"get_citation_info", "get_citing_papers", "get_references", "get_bibtex", "format_references"},
        comparison_tool: {"save_paper_analysis", "get_paper_analysis", "compare_papers", "get_comparable_results",
                          "check_evidence_grounding"},
        plot_tool: {"plot_results", "plot_custom", "plot_publication_timeline"},
        github_tool: {"find_code_for_paper", "get_repo_health", "read_repo_readme", "search_repositories"},
    }
    for module, names in expected.items():
        async with connect(module.mcp) as session:
            tools = (await session.list_tools()).tools
            assert {t.name for t in tools} == names
            assert all(t.description for t in tools)


async def test_search_merges_sources_with_rrf(mock_apis):
    from research_assistant.mcp_servers.paper_search import mcp

    async with connect(mcp) as session:
        data = structured(await session.call_tool("search_papers", {"query": "low-rank adaptation LLM", "max_results": 5}))
    ids = [p["paper_id"] for p in data["papers"]]
    assert ids[0] == f"arxiv:{LORA_ID}", "found by both sources, so ranked first"
    assert len(ids) == len(set(ids)) == 3  # LoRA de-duplicated across sources
    lora = data["papers"][0]
    assert set(lora["sources"]) == {"arxiv", "semantic_scholar"}
    assert lora["citation_count"] == 9000 and lora["code_links"] == ["https://github.com/microsoft/LoRA"]
    assert data["errors"] == []


async def test_search_survives_one_source_failing(mock_apis):
    from httpx import Response

    from research_assistant.mcp_servers.paper_search import mcp

    mock_apis.get("https://api.semanticscholar.org/graph/v1/paper/search").mock(return_value=Response(400, text="bad"))
    async with connect(mcp) as session:
        data = structured(await session.call_tool("search_papers", {"query": "lora"}))
    assert data["n_results"] == 2 and data["errors"][0].startswith("semantic_scholar")


async def test_reader_ingest_search_sections_equations(mock_apis):
    from research_assistant.mcp_servers.paper_reader import mcp

    async with connect(mcp) as session:
        summary = structured(await session.call_tool("ingest_paper", {"paper_id": f"arxiv:{LORA_ID}"}))
        assert summary["status"] == "full_text" and summary["source"] == "latex+pdf"
        assert summary["n_equations"] == 2 and summary["n_chunks"] > 0
        assert "https://github.com/microsoft/LoRA" in summary["code_links"]

        again = structured(await session.call_tool("ingest_paper", {"paper_id": LORA_ID}))
        assert again["cached"] is True

        hits = structured(await session.call_tool("search_paper", {"query": "accuracy on MNLI GLUE benchmark", "k": 2}))
        assert "MNLI" in hits["passages"][0]["text"]

        sec = structured(await session.call_tool("get_paper_section", {"paper_id": f"arxiv:{LORA_ID}", "section": "experiment"}))
        assert sec["found"] and "87.5" in sec["text"]

        missing = structured(await session.call_tool("get_paper_section", {"paper_id": f"arxiv:{LORA_ID}", "section": "zzz"}))
        assert missing["found"] is False and missing["available_sections"]

        eqs = structured(await session.call_tool("get_equations", {"paper_id": f"arxiv:{LORA_ID}"}))
        assert eqs["equations"][0]["label"] == "eq:lora"

        res = await session.read_resource(f"paper://arxiv_{LORA_ID}/fulltext")
        assert "LoRA" in res.contents[0].text


async def test_reader_falls_back_to_abstract(mock_apis):
    from httpx import Response

    from research_assistant.mcp_servers.paper_reader import mcp

    mock_apis.get(url__regex=r"https://arxiv\.org/pdf/.*").mock(return_value=Response(404))
    mock_apis.get(url__regex=r"https://arxiv\.org/e-print/.*").mock(return_value=Response(404))
    async with connect(mcp) as session:
        summary = structured(await session.call_tool("ingest_paper", {"paper_id": f"arxiv:{PREFIX_ID}"}))
    assert summary["status"] == "abstract_only" and summary["sections"][0]["title"] == "Abstract"


async def test_reader_errors_are_reported_not_raised():
    from research_assistant.mcp_servers.paper_reader import mcp

    async with connect(mcp) as session:
        result = await session.call_tool("get_equations", {"paper_id": "arxiv:0000.00000"})
    assert result.isError and "ingest_paper" in result.content[0].text


async def test_citation_tools(mock_apis):
    from research_assistant.mcp_servers.citation_tool import mcp

    pid = f"arxiv:{LORA_ID}"
    async with connect(mcp) as session:
        info = structured(await session.call_tool("get_citation_info", {"paper_id": pid}))
        assert info["citation_count"] == 9000
        citing = structured(await session.call_tool("get_citing_papers", {"paper_id": pid}))
        assert citing["citing_papers"][0]["paper_id"] == "arxiv:2305.14314"
        bib = structured(await session.call_tool("get_bibtex", {"paper_id": pid}))
        assert bib["source"] == "semantic_scholar"
        # PREFIX is not on S2 (404): falls back to generated BibTeX from cached arXiv metadata
        from research_assistant.clients.arxiv import ArxivClient
        from research_assistant.storage import save_paper_meta
        client = ArxivClient()
        save_paper_meta((await client.get([PREFIX_ID]))[0])
        await client.aclose()
        bib2 = structured(await session.call_tool("get_bibtex", {"paper_id": f"arxiv:{PREFIX_ID}"}))
        assert bib2["source"] == "generated" and "@article{li2021prefix" in bib2["bibtex"]
        assert "title = {{Prefix-Tuning" in bib2["bibtex"]
        refs = structured(await session.call_tool("format_references", {"paper_ids": [pid, f"arxiv:{PREFIX_ID}"]}))
        assert refs["markdown"].startswith("[1] Hu, E. J., & Shen, Y. (2021). LoRA: Low-Rank Adaptation of Large Language Models. ICLR.")
        assert "[2] Li, X. L., & Liang, P. (2021)" in refs["markdown"]


def _analysis(pid, title, value, evidence):
    return PaperAnalysis(
        paper_id=pid, title=title, problem="Fine-tuning is expensive.", approach_category="Low-rank adaptation",
        methodology="Adds trainable low-rank matrices.", key_contributions=["c1"], datasets=["GLUE (MNLI)", "WikiSQL"],
        metrics=["accuracy"], results=[ExtractedResult(dataset="MNLI", metric="Accuracy", value=value, method=title.split(":")[0],
                                                       is_proposed_method=True, evidence=evidence)],
    )


async def test_comparison_and_plot_tools(mock_apis):
    from research_assistant.mcp_servers import comparison_tool, paper_reader, plot_tool

    async with connect(paper_reader.mcp) as session:
        structured(await session.call_tool("ingest_paper", {"paper_id": f"arxiv:{LORA_ID}"}))

    lora = _analysis(f"arxiv:{LORA_ID}", "LoRA: Low-Rank Adaptation", 87.5, "LoRA achieves an accuracy of 87.5 on MNLI")
    other = _analysis("s2:" + "b" * 40, "QLoRA: Quantized", 86.9, "made-up quote")
    async with connect(comparison_tool.mcp) as session:
        saved = structured(await session.call_tool("save_paper_analysis", {"analysis": lora.model_dump()}))
        assert saved["grounding"]["grounding_rate"] == 1.0
        structured(await session.call_tool("save_paper_analysis", {"analysis": other.model_dump()}))
        ids = [lora.paper_id, other.paper_id]
        cmp = structured(await session.call_tool("compare_papers", {"paper_ids": ids, "code_available": {lora.paper_id: True}}))
        assert "GLUE (MNLI)" in cmp["shared_datasets"] and "| LoRA" in cmp["markdown_table"] and "✅" in cmp["markdown_table"]
        groups = structured(await session.call_tool("get_comparable_results", {"paper_ids": ids}))
        assert groups["n_groups"] == 1 and groups["groups"][0]["entries"][0]["value"] == 87.5

    async with connect(plot_tool.mcp) as session:
        result = await session.call_tool("plot_results", {"dataset": "MNLI", "metric": "accuracy", "paper_ids": ids})
        assert not result.isError
        kinds = [c.type for c in result.content]
        assert kinds == ["image", "text"]
        info = json.loads(result.content[1].text)
        from pathlib import Path
        assert Path(info["path"]).read_bytes()[:4] == b"\x89PNG"
        tl = await session.call_tool("plot_publication_timeline", {"paper_ids": [lora.paper_id]})
        assert [c.type for c in tl.content] == ["image", "text"]  # metadata was cached by ingest_paper
        none = await session.call_tool("plot_publication_timeline", {"paper_ids": ["s2:unknown"]})
        assert none.isError and "No papers" in none.content[0].text


async def test_github_tools(mock_apis):
    from research_assistant.mcp_servers.github_tool import mcp

    async with connect(mcp) as session:
        found = structured(await session.call_tool("find_code_for_paper", {
            "title": "LoRA: Low-Rank Adaptation of Large Language Models", "arxiv_id": LORA_ID,
            "known_links": ["https://github.com/microsoft/LoRA."]}))
        cands = found["candidates"]
        assert cands[0]["repo"] == "microsoft/LoRA" and cands[0]["evidence"] == "paper_link"
        assert cands[1]["repo"] == "someone/lora-reimpl"
        health = structured(await session.call_tool("get_repo_health", {"repo": "https://github.com/microsoft/LoRA", "arxiv_id": LORA_ID}))
        assert health["readme_mentions_paper"] and health["has_dependency_file"] and health["license"] == "MIT"
        assert health["mentions_pretrained_weights"] and 70 <= health["reproducibility_score"] <= 100
