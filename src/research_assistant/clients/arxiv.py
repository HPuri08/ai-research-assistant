"""arXiv API client (Atom feed). Docs: https://info.arxiv.org/help/api/user-manual.html

arXiv asks clients to wait 3 seconds between requests, which the rate limiter enforces.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import xml.etree.ElementTree as ET

import httpx

from research_assistant.clients.http import RateLimiter, make_client, request_with_retry
from research_assistant.models import Paper, clean_arxiv_id, make_paper_id

API_URL = "https://export.arxiv.org/api/query"
PDF_URL = "https://arxiv.org/pdf/{id}"
SOURCE_URL = "https://arxiv.org/e-print/{id}"

NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
GITHUB_LINK_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", re.I)

_STOPWORDS = {
    "a", "an", "and", "are", "for", "from", "how", "in", "is", "of", "on", "or", "the", "to",
    "what", "which", "with", "do", "does", "can", "using", "via", "vs", "versus", "into", "by",
}

_limiter = RateLimiter(3.0)


def build_search_query(query: str) -> str:
    """Turn a natural-language query into arXiv search syntax.

    Queries that already use arXiv field syntax (ti:, abs:, cat:, all:) are passed through.
    """
    if re.search(r"\b(ti|abs|au|cat|all|co|jr|id):", query):
        return query
    phrases = re.findall(r'"([^"]+)"', query)
    rest = re.sub(r'"[^"]+"', " ", query)
    terms = [t for t in re.findall(r"[A-Za-z0-9\-]+", rest) if t.lower() not in _STOPWORDS and len(t) > 1]
    parts = [f'all:"{p}"' for p in phrases] + [f"all:{t}" for t in terms]
    return " AND ".join(parts) if parts else f"all:{query}"


def extract_github_links(text: str) -> list[str]:
    links = []
    for raw in GITHUB_LINK_RE.findall(text or ""):
        link = raw.rstrip(".,);]").removesuffix(".git")
        if link.lower() not in {x.lower() for x in links}:
            links.append(link)
    return links


def parse_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("a:entry", NS):
        raw_id = entry.findtext("a:id", default="", namespaces=NS)
        if not raw_id or "api/errors" in raw_id:
            continue
        arxiv_id = clean_arxiv_id(raw_id)
        title = " ".join(entry.findtext("a:title", default="", namespaces=NS).split())
        abstract = " ".join(entry.findtext("a:summary", default="", namespaces=NS).split())
        comment = entry.findtext("arxiv:comment", default="", namespaces=NS) or ""
        published = entry.findtext("a:published", default="", namespaces=NS)
        authors = [a.findtext("a:name", default="", namespaces=NS) for a in entry.findall("a:author", NS)]
        pdf_url = next(
            (link.get("href") for link in entry.findall("a:link", NS) if link.get("title") == "pdf"),
            PDF_URL.format(id=arxiv_id),
        )
        papers.append(
            Paper(
                paper_id=make_paper_id(arxiv_id=arxiv_id),
                title=title,
                authors=[a for a in authors if a],
                year=int(published[:4]) if published[:4].isdigit() else None,
                abstract=abstract,
                venue=entry.findtext("arxiv:journal_ref", default=None, namespaces=NS),
                arxiv_id=arxiv_id,
                doi=entry.findtext("arxiv:doi", default=None, namespaces=NS),
                url=f"https://arxiv.org/abs/{arxiv_id}",
                pdf_url=pdf_url.replace("http://", "https://"),
                categories=[c.get("term") for c in entry.findall("a:category", NS) if c.get("term")],
                code_links=extract_github_links(f"{comment} {abstract}"),
                sources=["arxiv"],
            )
        )
    return papers


class ArxivClient:
    def __init__(self, client: httpx.AsyncClient | None = None):
        self._client = client or make_client()

    async def search(self, query: str, max_results: int = 10, sort_by: str = "relevance") -> list[Paper]:
        params = {
            "search_query": build_search_query(query),
            "start": 0,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
        resp = await request_with_retry(self._client, "GET", API_URL, params=params, limiter=_limiter)
        return parse_feed(resp.text)

    async def get(self, arxiv_ids: list[str]) -> list[Paper]:
        ids = ",".join(clean_arxiv_id(i) for i in arxiv_ids)
        resp = await request_with_retry(
            self._client, "GET", API_URL, params={"id_list": ids, "max_results": len(arxiv_ids)},
            limiter=_limiter,
        )
        return parse_feed(resp.text)

    async def download_pdf(self, arxiv_id: str) -> bytes:
        resp = await request_with_retry(
            self._client, "GET", PDF_URL.format(id=clean_arxiv_id(arxiv_id)), limiter=_limiter
        )
        return resp.content

    async def download_latex_source(self, arxiv_id: str) -> dict[str, str]:
        """Download the LaTeX source bundle and return {filename: tex_text}. Empty if unavailable."""
        resp = await request_with_retry(
            self._client, "GET", SOURCE_URL.format(id=clean_arxiv_id(arxiv_id)), limiter=_limiter
        )
        return unpack_latex_bundle(resp.content)

    async def aclose(self) -> None:
        await self._client.aclose()


def unpack_latex_bundle(data: bytes, max_bytes: int = 5_000_000) -> dict[str, str]:
    """arXiv e-prints are a gzipped tar, a gzipped single .tex file, or a PDF (no source)."""
    if data[:4] == b"%PDF":
        return {}
    raw = data
    if data[:2] == b"\x1f\x8b":
        try:
            raw = gzip.decompress(data)
        except OSError:
            return {}
    files: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            total = 0
            for member in tar.getmembers():
                # Only read regular .tex files; never extract to disk (path traversal safe).
                if not member.isfile() or not member.name.endswith(".tex"):
                    continue
                total += member.size
                if total > max_bytes:
                    break
                f = tar.extractfile(member)
                if f:
                    files[member.name] = f.read().decode("utf-8", errors="replace")
    except tarfile.ReadError:
        text = raw.decode("utf-8", errors="replace")
        if "\\begin{document}" in text or "\\section" in text:
            files["main.tex"] = text
    return files
