"""MCP server: citation_tool — citation graph, citation metrics and reference formatting.

Reference lists in the final review are built here from metadata, never written by the LLM,
which rules out hallucinated references.
"""

from __future__ import annotations

import logging
import re

from research_assistant.clients.semantic_scholar import SemanticScholarClient, parse_paper
from research_assistant.mcp_servers._common import READ_ONLY_WEB, create_server, run_server
from research_assistant.mcp_servers.paper_search import compact
from research_assistant.models import Paper
from research_assistant.storage import load_paper_meta, save_paper_meta

log = logging.getLogger(__name__)

mcp = create_server(
    "citation_tool",
    instructions=(
        "Citation information for papers. Use get_citing_papers / get_references to explore the citation "
        "graph (find newer follow-up work or seminal predecessors), get_citation_info for impact metrics, "
        "and format_references / get_bibtex to build reference lists."
    ),
)


async def _paper(paper_id: str) -> Paper:
    cached = load_paper_meta(paper_id)
    if cached:
        return cached
    s2 = SemanticScholarClient()
    try:
        paper = parse_paper(await s2.get_paper(paper_id))
    finally:
        await s2.aclose()
    if not paper:
        raise ValueError(f"Unknown paper {paper_id}")
    save_paper_meta(paper)
    return paper


def make_bibtex(paper: Paper) -> str:
    first = re.sub(r"[^A-Za-z]", "", paper.authors[0].split()[-1]).lower() if paper.authors else "anon"
    word = next((w for w in re.findall(r"[A-Za-z]+", paper.title) if len(w) > 3), "paper").lower()
    key = f"{first}{paper.year or ''}{word}"
    fields = {
        "title": "{" + paper.title + "}",
        "author": " and ".join(paper.authors) or "Unknown",
        "year": str(paper.year or ""),
    }
    if paper.arxiv_id:
        fields |= {"eprint": paper.arxiv_id, "archivePrefix": "arXiv", "journal": paper.venue or f"arXiv preprint arXiv:{paper.arxiv_id}"}
    elif paper.venue:
        fields["journal"] = paper.venue
    if paper.doi:
        fields["doi"] = paper.doi
    if paper.url:
        fields["url"] = paper.url
    # Title is pre-wrapped in braces, giving {{Title}} so BibTeX keeps its capitalisation.
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
    return f"@article{{{key},\n{body}\n}}"


def format_reference(paper: Paper, style: str = "apa") -> str:
    authors = paper.authors or ["Unknown"]
    link = f"https://arxiv.org/abs/{paper.arxiv_id}" if paper.arxiv_id else (paper.url or "")
    venue = paper.venue or (f"arXiv:{paper.arxiv_id}" if paper.arxiv_id else "")
    if style == "ieee":
        names = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        return f'{names}, "{paper.title}," {venue}, {paper.year or "n.d."}. {link}'.strip()
    # APA-like: Surname, I., Surname, I., & Surname, I. (Year). Title. Venue. URL
    def apa_name(full: str) -> str:
        parts = full.split()
        return f"{parts[-1]}, {' '.join(p[0] + '.' for p in parts[:-1])}" if len(parts) > 1 else full

    names = [apa_name(a) for a in authors[:6]]
    name_str = ", ".join(names[:-1]) + f", & {names[-1]}" if len(names) > 1 else names[0]
    if len(authors) > 6:
        name_str += ", et al."
    return f"{name_str} ({paper.year or 'n.d.'}). {paper.title}. {venue}. {link}".replace(" . ", " ").strip()


@mcp.tool(annotations=READ_ONLY_WEB)
async def get_citation_info(paper_id: str) -> dict:
    """Citation count, influential citation count, venue and year for a paper."""
    s2 = SemanticScholarClient()
    try:
        data = await s2.get_paper(paper_id)
    finally:
        await s2.aclose()
    paper = parse_paper(data)
    if paper:
        cached = load_paper_meta(paper_id)
        if cached:
            cached.citation_count = paper.citation_count
            cached.influential_citation_count = paper.influential_citation_count
            save_paper_meta(cached)
    return {
        "paper_id": paper_id,
        "title": data.get("title"),
        "year": data.get("year"),
        "venue": data.get("venue"),
        "citation_count": data.get("citationCount"),
        "influential_citation_count": data.get("influentialCitationCount"),
    }


@mcp.tool(annotations=READ_ONLY_WEB)
async def get_citing_papers(paper_id: str, limit: int = 15) -> dict:
    """Papers that cite this paper (newer follow-up work). Useful to find recent advances."""
    s2 = SemanticScholarClient()
    try:
        papers = await s2.get_citations(paper_id, limit=max(1, min(limit, 50)))
    finally:
        await s2.aclose()
    for p in papers:
        if not load_paper_meta(p.paper_id):
            save_paper_meta(p)
    papers.sort(key=lambda p: p.citation_count or 0, reverse=True)
    return {"paper_id": paper_id, "citing_papers": [compact(p, abstract_chars=0) for p in papers]}


@mcp.tool(annotations=READ_ONLY_WEB)
async def get_references(paper_id: str, limit: int = 20) -> dict:
    """Papers this paper cites (its foundations). Useful to find seminal earlier work."""
    s2 = SemanticScholarClient()
    try:
        papers = await s2.get_references(paper_id, limit=max(1, min(limit, 50)))
    finally:
        await s2.aclose()
    for p in papers:
        if not load_paper_meta(p.paper_id):
            save_paper_meta(p)
    papers.sort(key=lambda p: p.citation_count or 0, reverse=True)
    return {"paper_id": paper_id, "references": [compact(p, abstract_chars=0) for p in papers]}


@mcp.tool(annotations=READ_ONLY_WEB)
async def get_bibtex(paper_id: str) -> dict:
    """BibTeX entry for a paper (from Semantic Scholar, or generated from metadata as a fallback)."""
    bibtex = None
    s2 = SemanticScholarClient()
    try:
        bibtex = await s2.get_bibtex(paper_id)
    except Exception as exc:
        log.info("S2 BibTeX unavailable for %s: %s", paper_id, exc)
    finally:
        await s2.aclose()
    if not bibtex:
        bibtex = make_bibtex(await _paper(paper_id))
        return {"paper_id": paper_id, "bibtex": bibtex, "source": "generated"}
    return {"paper_id": paper_id, "bibtex": bibtex, "source": "semantic_scholar"}


@mcp.tool(annotations=READ_ONLY_WEB)
async def format_references(paper_ids: list[str], style: str = "apa") -> dict:
    """Numbered reference list ([1], [2], ...) in the given order, plus a combined BibTeX file.

    Args:
        paper_ids: Papers in citation-number order.
        style: 'apa' or 'ieee'.
    """
    refs, bib = [], []
    for i, pid in enumerate(paper_ids, 1):
        paper = await _paper(pid)
        refs.append({"number": i, "paper_id": pid, "text": format_reference(paper, style)})
        bib.append(make_bibtex(paper))
    markdown = "\n".join(f"[{r['number']}] {r['text']}" for r in refs)
    return {"references": refs, "markdown": markdown, "bibtex": "\n\n".join(bib)}


def main() -> None:
    run_server(mcp, "citation_tool")


if __name__ == "__main__":
    main()
