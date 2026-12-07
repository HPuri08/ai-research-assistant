"""MCP server: paper_search — search arXiv + Semantic Scholar and merge the results.

Results from both sources are de-duplicated (by arXiv id, then normalised title) and ranked
with reciprocal rank fusion, so a paper ranked highly by both sources rises to the top.
"""

from __future__ import annotations

import asyncio
import logging
import math

from research_assistant.clients.arxiv import ArxivClient
from research_assistant.clients.semantic_scholar import SemanticScholarClient, parse_paper
from research_assistant.config import get_settings
from research_assistant.mcp_servers._common import READ_ONLY_WEB, create_server, run_server
from research_assistant.models import Paper, clean_arxiv_id, normalize_title
from research_assistant.storage import load_paper_meta, save_paper_meta

log = logging.getLogger(__name__)

mcp = create_server(
    "paper_search",
    instructions=(
        "Search academic papers on arXiv and Semantic Scholar. Use search_papers with focused queries "
        "(3-8 keywords). Paper ids look like 'arxiv:2106.09685' or 's2:<sha>' and are accepted by every "
        "other research tool."
    ),
)


def merge_papers(a: Paper, b: Paper) -> Paper:
    """Combine two records of the same paper, keeping the most informative field values."""
    data = a.model_dump()
    for key, value in b.model_dump().items():
        if key in ("sources", "code_links", "categories", "authors"):
            merged = list(dict.fromkeys([*data.get(key, []), *value])) if key != "authors" else (data[key] or value)
            data[key] = merged
        elif data.get(key) in (None, "", []) and value not in (None, "", []):
            data[key] = value
    if b.citation_count is not None:  # S2 citation counts are authoritative
        data["citation_count"] = b.citation_count
        data["influential_citation_count"] = b.influential_citation_count
    if data.get("arxiv_id"):
        data["paper_id"] = f"arxiv:{data['arxiv_id']}"
    return Paper(**data)


def fuse(result_lists: list[list[Paper]], k: int = 60) -> list[tuple[Paper, float]]:
    """Reciprocal rank fusion over several ranked lists, with de-duplication."""
    merged: dict[str, Paper] = {}
    scores: dict[str, float] = {}
    alias: dict[str, str] = {}  # arxiv id / normalised title -> merged key

    for results in result_lists:
        for rank, paper in enumerate(results):
            keys = [f"t:{normalize_title(paper.title)}"]
            if paper.arxiv_id:
                keys.insert(0, f"a:{paper.arxiv_id}")
            existing = next((alias[x] for x in keys if x in alias), None)
            key = existing or keys[0]
            merged[key] = merge_papers(merged[key], paper) if existing else paper
            for x in keys:
                alias[x] = key
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    ranked = []
    for key, paper in merged.items():
        # Small, capped boost for well-cited work so seminal papers are not buried.
        boost = 0.002 * math.log1p(paper.citation_count or 0)
        ranked.append((paper, scores[key] + boost))
    return sorted(ranked, key=lambda x: x[1], reverse=True)


def compact(paper: Paper, score: float | None = None, abstract_chars: int = 500) -> dict:
    """What the LLM sees: enough to judge relevance, without blowing up the context window."""
    out = {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "authors": paper.authors[:4] + (["et al."] if len(paper.authors) > 4 else []),
        "year": paper.year,
        "venue": paper.venue,
        "citation_count": paper.citation_count,
        "abstract": paper.abstract[:abstract_chars] + ("…" if len(paper.abstract) > abstract_chars else ""),
        "code_links": paper.code_links,
        "sources": paper.sources,
    }
    if score is not None:
        out["relevance_score"] = round(score, 4)
    return out


@mcp.tool(annotations=READ_ONLY_WEB)
async def search_papers(
    query: str,
    max_results: int = 10,
    sources: list[str] | None = None,
    year_from: int | None = None,
) -> dict:
    """Search academic papers on arXiv and Semantic Scholar.

    Args:
        query: Keywords describing the topic, e.g. "parameter efficient fine-tuning large language models".
        max_results: Number of merged results to return (1-30).
        sources: Subset of ["arxiv", "semantic_scholar"]. Defaults to both.
        year_from: Only return papers published in or after this year.
    """
    max_results = max(1, min(max_results, 30))
    sources = sources or ["arxiv", "semantic_scholar"]
    tasks, names = [], []
    arxiv, s2 = ArxivClient(), SemanticScholarClient()
    try:
        if "arxiv" in sources:
            tasks.append(arxiv.search(query, max_results=max_results))
            names.append("arxiv")
        if "semantic_scholar" in sources:
            tasks.append(s2.search(query, limit=max_results, year_from=year_from))
            names.append("semantic_scholar")
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await asyncio.gather(arxiv.aclose(), s2.aclose())

    lists, errors = [], []
    for name, res in zip(names, results, strict=True):
        if isinstance(res, Exception):
            log.warning("%s search failed: %s", name, res)
            errors.append(f"{name}: {res}")
        else:
            lists.append([p for p in res if not year_from or not p.year or p.year >= year_from])

    ranked = fuse(lists)[:max_results]
    for paper, _ in ranked:
        cached = load_paper_meta(paper.paper_id)
        save_paper_meta(merge_papers(cached, paper) if cached else paper)
    return {
        "query": query,
        "n_results": len(ranked),
        "papers": [compact(p, s) for p, s in ranked],
        "errors": errors,
    }


@mcp.tool(annotations=READ_ONLY_WEB)
async def get_paper(paper_id: str) -> dict:
    """Get full metadata for one paper (full abstract, authors, PDF url, citation count).

    Args:
        paper_id: 'arxiv:<id>', 's2:<id>', or a bare arXiv id like '2106.09685'.
    """
    if not paper_id.startswith(("arxiv:", "s2:")):
        paper_id = f"arxiv:{clean_arxiv_id(paper_id)}"
    cached = load_paper_meta(paper_id)
    if cached and cached.abstract:
        return cached.model_dump()

    paper: Paper | None = None
    if paper_id.startswith("arxiv:"):
        client = ArxivClient()
        try:
            found = await client.get([paper_id])
            paper = found[0] if found else None
        finally:
            await client.aclose()
    s2 = SemanticScholarClient()
    try:
        s2_paper = parse_paper(await s2.get_paper(paper_id))
        if s2_paper:
            paper = merge_papers(paper, s2_paper) if paper else s2_paper
    except Exception as exc:  # S2 may not index very new papers
        log.info("Semantic Scholar lookup failed for %s: %s", paper_id, exc)
    finally:
        await s2.aclose()

    if not paper:
        raise ValueError(f"Paper not found: {paper_id}")
    save_paper_meta(paper)
    return paper.model_dump()


@mcp.resource("papers://cached", mime_type="application/json")
def cached_papers() -> list[dict]:
    """All papers seen in previous searches (id, title, year)."""
    out = []
    for path in sorted(get_settings().papers_dir.glob("*.meta.json")):
        p = Paper.model_validate_json(path.read_text(encoding="utf-8"))
        out.append({"paper_id": p.paper_id, "title": p.title, "year": p.year})
    return out


@mcp.prompt()
def literature_review(topic: str, n_papers: int = 6) -> str:
    """Prompt template that drives a full literature review using the research tools."""
    return (
        f"Write a literature review on: {topic}\n\n"
        f"1. Use search_papers with 3-4 different queries to find candidate papers.\n"
        f"2. Pick the {n_papers} most relevant, mixing seminal and recent work.\n"
        "3. For each paper call ingest_paper, then search_paper / get_equations to extract the method, "
        "datasets and results.\n"
        "4. Use find_code_for_paper to check whether code is available.\n"
        "5. Compare approaches, identify gaps, and write the review with numbered citations [n]. "
        "Finish with get_bibtex for every cited paper."
    )


def main() -> None:
    run_server(mcp, "paper_search")


if __name__ == "__main__":
    main()
