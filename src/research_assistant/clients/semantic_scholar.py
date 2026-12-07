"""Semantic Scholar Graph API client. Docs: https://api.semanticscholar.org/api-docs/graph

Without an API key the shared rate limit is low, so requests are spaced out and 429s retried.
Get a free key at https://www.semanticscholar.org/product/api to make it much faster.
"""

from __future__ import annotations

import httpx

from research_assistant.clients.http import RateLimiter, make_client, request_with_retry
from research_assistant.config import get_settings
from research_assistant.models import Paper, clean_arxiv_id, make_paper_id

BASE = "https://api.semanticscholar.org/graph/v1"
PAPER_FIELDS = (
    "paperId,title,authors,year,abstract,venue,externalIds,citationCount,"
    "influentialCitationCount,openAccessPdf,url"
)
LINK_FIELDS = "paperId,title,authors,year,venue,externalIds,citationCount,url"

# Module-level so the limit holds across client instances (each MCP tool call makes its own).
_limiter_keyed = RateLimiter(1.1)
_limiter_anon = RateLimiter(3.0)


def to_s2_id(paper_id: str) -> str:
    """Our canonical id -> an id the S2 API accepts ('arXiv:2106.09685' or the S2 sha)."""
    if paper_id.startswith("arxiv:"):
        return f"arXiv:{clean_arxiv_id(paper_id)}"
    if paper_id.startswith("s2:"):
        return paper_id[3:]
    if paper_id.lower().startswith("doi:"):
        return f"DOI:{paper_id[4:]}"
    return paper_id


def parse_paper(item: dict) -> Paper | None:
    if not item or not item.get("title"):
        return None
    ext = item.get("externalIds") or {}
    arxiv_id = ext.get("ArXiv")
    pdf = (item.get("openAccessPdf") or {}).get("url") or None
    return Paper(
        paper_id=make_paper_id(arxiv_id=arxiv_id, s2_id=item.get("paperId")),
        title=item["title"],
        authors=[a.get("name", "") for a in item.get("authors") or [] if a.get("name")],
        year=item.get("year"),
        abstract=item.get("abstract") or "",
        venue=item.get("venue") or None,
        arxiv_id=clean_arxiv_id(arxiv_id) if arxiv_id else None,
        doi=ext.get("DOI"),
        s2_id=item.get("paperId"),
        url=item.get("url"),
        pdf_url=pdf or (f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else None),
        citation_count=item.get("citationCount"),
        influential_citation_count=item.get("influentialCitationCount"),
        sources=["semantic_scholar"],
    )


class SemanticScholarClient:
    def __init__(self, client: httpx.AsyncClient | None = None):
        settings = get_settings()
        headers = {"x-api-key": settings.semantic_scholar_api_key} if settings.semantic_scholar_api_key else {}
        self._client = client or make_client(headers=headers)
        self._limiter = _limiter_keyed if settings.semantic_scholar_api_key else _limiter_anon

    async def _get(self, path: str, **params) -> dict:
        resp = await request_with_retry(
            self._client, "GET", f"{BASE}{path}", params=params, limiter=self._limiter
        )
        return resp.json()

    async def search(self, query: str, limit: int = 10, year_from: int | None = None) -> list[Paper]:
        params = {"query": query, "limit": limit, "fields": PAPER_FIELDS}
        if year_from:
            params["year"] = f"{year_from}-"
        data = await self._get("/paper/search", **params)
        return [p for p in (parse_paper(x) for x in data.get("data") or []) if p]

    async def get_paper(self, paper_id: str, fields: str = PAPER_FIELDS) -> dict:
        return await self._get(f"/paper/{to_s2_id(paper_id)}", fields=fields)

    async def get_citations(self, paper_id: str, limit: int = 20) -> list[Paper]:
        data = await self._get(
            f"/paper/{to_s2_id(paper_id)}/citations", fields=LINK_FIELDS, limit=limit
        )
        return [p for p in (parse_paper(x.get("citingPaper")) for x in data.get("data") or []) if p]

    async def get_references(self, paper_id: str, limit: int = 20) -> list[Paper]:
        data = await self._get(
            f"/paper/{to_s2_id(paper_id)}/references", fields=LINK_FIELDS, limit=limit
        )
        return [p for p in (parse_paper(x.get("citedPaper")) for x in data.get("data") or []) if p]

    async def get_bibtex(self, paper_id: str) -> str | None:
        data = await self.get_paper(paper_id, fields="citationStyles")
        return (data.get("citationStyles") or {}).get("bibtex")

    async def aclose(self) -> None:
        await self._client.aclose()
