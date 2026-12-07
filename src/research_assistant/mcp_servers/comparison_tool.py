"""MCP server: comparison_tool — store structured paper analyses and compare them.

The analysis agent saves one PaperAnalysis per paper here; comparison is then deterministic:
a methodology matrix, shared benchmarks, and like-for-like result tables.
"""

from __future__ import annotations

from research_assistant.analysis import build_comparison, comparable_results, evidence_grounding
from research_assistant.mcp_servers._common import READ_ONLY_LOCAL, WRITES_LOCAL, create_server, run_server
from research_assistant.models import PaperAnalysis
from research_assistant.storage import load_analyses, load_analysis, load_parsed, save_analysis

mcp = create_server(
    "comparison_tool",
    instructions=(
        "Store and compare structured paper analyses. Save each analysis with save_paper_analysis, then use "
        "compare_papers for a methodology matrix and get_comparable_results for numbers reported on the "
        "same dataset and metric. Only compare numbers within the same dataset+metric group."
    ),
)


@mcp.tool(annotations=WRITES_LOCAL)
def save_paper_analysis(analysis: PaperAnalysis) -> dict:
    """Save (or overwrite) the structured analysis of one paper."""
    path = save_analysis(analysis)
    grounding = None
    parsed = load_parsed(analysis.paper_id)
    if parsed and analysis.results:
        grounding = evidence_grounding(analysis, parsed.full_text())
    return {"saved": True, "paper_id": analysis.paper_id, "path": str(path), "grounding": grounding}


@mcp.tool(annotations=READ_ONLY_LOCAL)
def get_paper_analysis(paper_id: str) -> dict:
    """Load the saved analysis of a paper."""
    analysis = load_analysis(paper_id)
    if not analysis:
        raise ValueError(f"No analysis saved for {paper_id}")
    return analysis.model_dump()


@mcp.tool(annotations=READ_ONLY_LOCAL)
def compare_papers(paper_ids: list[str], code_available: dict[str, bool] | None = None) -> dict:
    """Methodology comparison matrix across papers: approach family, datasets, metrics, baselines, compute.

    Also returns which datasets are shared by several papers and a ready-to-use markdown table.

    Args:
        paper_ids: Papers with saved analyses.
        code_available: Optional {paper_id: bool} from the GitHub agent, shown as a column.
    """
    analyses = load_analyses(paper_ids)
    missing = sorted(set(paper_ids) - {a.paper_id for a in analyses})
    return build_comparison(analyses, code_available) | {"missing_analyses": missing}


@mcp.tool(annotations=READ_ONLY_LOCAL)
def get_comparable_results(paper_ids: list[str], min_papers: int = 2) -> dict:
    """Group results reported on the same dataset + metric, ranked best-first.

    Each paper contributes its best number for its own proposed method. Groups reported by
    fewer than `min_papers` papers are left out.
    """
    groups = comparable_results(load_analyses(paper_ids), min_papers=min_papers)
    return {"n_groups": len(groups), "groups": groups}


@mcp.tool(annotations=READ_ONLY_LOCAL)
def check_evidence_grounding(paper_id: str) -> dict:
    """Check that each extracted result's evidence quote actually appears in the paper text."""
    analysis, parsed = load_analysis(paper_id), load_parsed(paper_id)
    if not analysis or not parsed:
        raise ValueError(f"Need both a saved analysis and an ingested paper for {paper_id}")
    return evidence_grounding(analysis, parsed.full_text())


def main() -> None:
    run_server(mcp, "comparison_tool")


if __name__ == "__main__":
    main()
