"""MCP server: paper_reader — download, parse, index and query paper full text (RAG).

ingest_paper  : PDF -> sections (+ equations from arXiv LaTeX source) -> chunks -> Chroma
search_paper  : semantic search over the chunks of one or many papers
get_paper_section / get_equations : targeted reads for the analysis agent
"""

from __future__ import annotations

import asyncio
import logging
from functools import lru_cache

from research_assistant.clients.arxiv import ArxivClient, extract_github_links
from research_assistant.clients.http import make_client, request_with_retry
from research_assistant.config import get_settings
from research_assistant.mcp_servers._common import READ_ONLY_LOCAL, WRITES_LOCAL, create_server, run_server
from research_assistant.models import Paper, ParsedPaper, Section, clean_arxiv_id, safe_filename
from research_assistant.parsing.chunking import chunk_sections
from research_assistant.parsing.latex import extract_equations
from research_assistant.parsing.pdf import parse_pdf
from research_assistant.storage import list_parsed, load_paper_meta, load_parsed, save_paper_meta, save_parsed

log = logging.getLogger(__name__)

mcp = create_server(
    "paper_reader",
    instructions=(
        "Read academic papers. Call ingest_paper(paper_id) once per paper before any other tool. "
        "Then use search_paper for targeted questions (e.g. 'datasets and evaluation metrics'), "
        "get_paper_section for whole sections, and get_equations for the paper's math in LaTeX."
    ),
)


@lru_cache
def get_store():
    from research_assistant.rag.store import PaperStore  # imports chromadb lazily

    return PaperStore()


async def _fetch_meta(paper_id: str) -> Paper | None:
    meta = load_paper_meta(paper_id)
    if meta or not paper_id.startswith("arxiv:"):
        return meta
    client = ArxivClient()
    try:
        found = await client.get([paper_id])
    finally:
        await client.aclose()
    if found:
        save_paper_meta(found[0])
        return found[0]
    return None


async def _download_pdf(meta: Paper | None, paper_id: str, pdf_url: str | None) -> bytes | None:
    try:
        if paper_id.startswith("arxiv:") and not pdf_url:
            client = ArxivClient()
            try:
                return await client.download_pdf(paper_id)
            finally:
                await client.aclose()
        url = pdf_url or (meta.pdf_url if meta else None)
        if not url:
            return None
        async with make_client() as client:
            resp = await request_with_retry(client, "GET", url, max_retries=2)
        return resp.content if resp.content[:4] == b"%PDF" else None
    except Exception as exc:
        log.warning("PDF download failed for %s: %s", paper_id, exc)
        return None


async def _latex_equations(paper_id: str):
    if not paper_id.startswith("arxiv:"):
        return []
    client = ArxivClient()
    try:
        files = await client.download_latex_source(paper_id)
        return extract_equations(files)
    except Exception as exc:
        log.info("No LaTeX source for %s: %s", paper_id, exc)
        return []
    finally:
        await client.aclose()


def summarize(parsed: ParsedPaper, n_chunks: int | None = None) -> dict:
    return {
        "paper_id": parsed.paper_id,
        "title": parsed.title,
        "status": parsed.status,
        "source": parsed.source,
        "n_pages": parsed.n_pages,
        "sections": [{"title": s.title, "chars": len(s.text)} for s in parsed.sections],
        "n_chunks": n_chunks,
        "n_equations": len(parsed.equations),
        "code_links": parsed.code_links,
    }


async def ingest(paper_id: str, pdf_url: str | None = None, force: bool = False) -> dict:
    settings = get_settings()
    if paper_id[0].isdigit():
        paper_id = f"arxiv:{clean_arxiv_id(paper_id)}"
    if not force and (existing := load_parsed(paper_id)):
        return summarize(existing, await asyncio.to_thread(get_store().count, paper_id)) | {"cached": True}

    meta = await _fetch_meta(paper_id)
    pdf, equations = await asyncio.gather(_download_pdf(meta, paper_id, pdf_url), _latex_equations(paper_id))

    if pdf:
        sections, n_pages, raw = await asyncio.to_thread(parse_pdf, pdf)
        parsed = ParsedPaper(
            paper_id=paper_id, title=meta.title if meta else "", status="full_text",
            sections=sections, equations=equations, n_pages=n_pages,
            code_links=list(dict.fromkeys([*(meta.code_links if meta else []), *extract_github_links(raw)])),
            source="latex+pdf" if equations else "pdf",
        )
    elif meta and meta.abstract:
        parsed = ParsedPaper(
            paper_id=paper_id, title=meta.title, status="abstract_only", source="abstract",
            sections=[Section(title="Abstract", text=meta.abstract)], equations=equations,
            code_links=meta.code_links,
        )
    else:
        raise ValueError(f"Could not retrieve PDF or abstract for {paper_id}")

    chunks = chunk_sections(parsed.sections, settings.chunk_size, settings.chunk_overlap)
    n = await asyncio.to_thread(get_store().add_chunks, paper_id, chunks)
    save_parsed(parsed)
    return summarize(parsed, n) | {"cached": False}


@mcp.tool(annotations=WRITES_LOCAL)
async def ingest_paper(paper_id: str, pdf_url: str | None = None, force: bool = False) -> dict:
    """Download a paper, extract its sections and equations, and index it for search.

    Must be called before the other paper_reader tools. Cached after the first call.

    Args:
        paper_id: 'arxiv:<id>' or 's2:<id>' from search_papers.
        pdf_url: Optional direct PDF link (needed for non-arXiv papers without an open-access PDF).
        force: Re-download and re-index even if cached.
    """
    return await ingest(paper_id, pdf_url, force)


@mcp.tool(annotations=READ_ONLY_LOCAL)
async def search_paper(query: str, paper_ids: list[str] | None = None, k: int = 5) -> dict:
    """Semantic search over ingested paper text. Returns the most relevant passages.

    Args:
        query: What to look for, e.g. "training datasets and evaluation metrics".
        paper_ids: Restrict to these papers (default: all ingested papers).
        k: Number of passages (1-15).
    """
    hits = await asyncio.to_thread(get_store().search, query, paper_ids, max(1, min(k, 15)))
    return {"query": query, "passages": hits}


@mcp.tool(annotations=READ_ONLY_LOCAL)
def get_paper_section(paper_id: str, section: str, max_chars: int = 6000) -> dict:
    """Return the text of one section, matched by (partial, case-insensitive) title, e.g. 'experiments'.

    Args:
        paper_id: An ingested paper id.
        section: Section title or part of it.
        max_chars: Truncate long sections.
    """
    parsed = load_parsed(paper_id)
    if not parsed:
        raise ValueError(f"{paper_id} is not ingested yet; call ingest_paper first")
    wanted = section.lower()
    matches = [s for s in parsed.sections if wanted in s.title.lower()]
    if not matches:
        return {"paper_id": paper_id, "found": False, "available_sections": [s.title for s in parsed.sections]}
    text = "\n\n".join(f"## {s.title}\n{s.text}" for s in matches)
    return {"paper_id": paper_id, "found": True, "sections": [s.title for s in matches],
            "text": text[:max_chars], "truncated": len(text) > max_chars}


@mcp.tool(annotations=READ_ONLY_LOCAL)
def get_equations(paper_id: str, max_equations: int = 15) -> dict:
    """Return equations (LaTeX) with the sentence that introduces each one. arXiv papers only.

    Args:
        paper_id: An ingested paper id.
        max_equations: Limit on equations returned.
    """
    parsed = load_parsed(paper_id)
    if not parsed:
        raise ValueError(f"{paper_id} is not ingested yet; call ingest_paper first")
    return {
        "paper_id": paper_id,
        "n_total": len(parsed.equations),
        "equations": [e.model_dump() for e in parsed.equations[:max_equations]],
    }


@mcp.tool(annotations=READ_ONLY_LOCAL)
def list_ingested_papers() -> dict:
    """List papers that have already been ingested."""
    return {"papers": [{"paper_id": p.paper_id, "title": p.title, "status": p.status} for p in list_parsed()]}


@mcp.resource("paper://{paper_key}/fulltext", mime_type="text/markdown")
def paper_fulltext(paper_key: str) -> str:
    """Full parsed text of an ingested paper. paper_key is the id with ':' replaced by '_', e.g. arxiv_2106.09685."""
    for parsed in list_parsed():
        if safe_filename(parsed.paper_id) == paper_key:
            return f"# {parsed.title}\n\n{parsed.full_text()}"
    raise ValueError(f"No ingested paper with key {paper_key}")


def main() -> None:
    run_server(mcp, "paper_reader")


if __name__ == "__main__":
    main()
