"""MCP server: github_tool — find a paper's code and assess how reproducible it is.

Candidate repos are collected from three sources, strongest first:
  1. GitHub links printed in the paper itself          -> 'paper_link'   (likely official)
  2. Repos whose README mentions the arXiv id          -> 'readme_cites_arxiv_id'
  3. Repos matching the paper title                    -> 'title_match'  (often unofficial)
"""

from __future__ import annotations

import logging
import re

from research_assistant.clients.github import GitHubClient, parse_repo
from research_assistant.mcp_servers._common import READ_ONLY_WEB, create_server, run_server
from research_assistant.models import clean_arxiv_id
from research_assistant.storage import load_paper_meta, load_parsed

log = logging.getLogger(__name__)

mcp = create_server(
    "github_tool",
    instructions=(
        "Find and assess source code for papers. Start with find_code_for_paper, check the best candidate "
        "with get_repo_health, and read_repo_readme if you need to confirm it is the official implementation."
    ),
)

_TITLE_STOP = {"a", "an", "the", "of", "for", "and", "on", "in", "with", "to", "via", "is", "are", "towards", "toward"}


def title_query(title: str, max_words: int = 6) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", title) if w.lower() not in _TITLE_STOP]
    return " ".join(words[:max_words])


@mcp.tool(annotations=READ_ONLY_WEB)
async def find_code_for_paper(
    title: str,
    arxiv_id: str | None = None,
    paper_id: str | None = None,
    known_links: list[str] | None = None,
) -> dict:
    """Find candidate GitHub repositories implementing a paper, ranked by how strong the evidence is.

    Args:
        title: Paper title.
        arxiv_id: arXiv id if known (strongest search signal).
        paper_id: Our paper id; links found in the ingested PDF are included automatically.
        known_links: Any code URLs you already know about.
    """
    if paper_id and paper_id.startswith("arxiv:") and not arxiv_id:
        arxiv_id = paper_id.removeprefix("arxiv:")
    arxiv_id = clean_arxiv_id(arxiv_id) if arxiv_id else None

    links = list(known_links or [])
    if paper_id:
        for source in (load_parsed(paper_id), load_paper_meta(paper_id)):
            if source:
                links += source.code_links

    candidates: dict[str, dict] = {}

    def add(repo: str, evidence: str, **extra) -> None:
        try:
            repo = parse_repo(repo)
        except ValueError:
            return
        key = repo.lower()
        if key not in candidates:
            candidates[key] = {"repo": repo, "url": f"https://github.com/{repo}", "evidence": evidence, **extra}

    for link in links:
        add(link, "paper_link")

    client = GitHubClient()
    errors = []
    try:
        if arxiv_id:
            try:
                for r in await client.search_repositories(f'"{arxiv_id}" in:readme', limit=5):
                    add(r["repo"], "readme_cites_arxiv_id", stars=r["stars"], description=r["description"])
            except Exception as exc:
                errors.append(f"arxiv-id search: {exc}")
        if len(candidates) < 3:
            try:
                for r in await client.search_repositories(f"{title_query(title)} in:name,description,readme", limit=5):
                    add(r["repo"], "title_match", stars=r["stars"], description=r["description"])
            except Exception as exc:
                errors.append(f"title search: {exc}")
    finally:
        await client.aclose()

    order = {"paper_link": 0, "readme_cites_arxiv_id": 1, "title_match": 2}
    ranked = sorted(candidates.values(), key=lambda c: (order[c["evidence"]], -(c.get("stars") or 0)))[:6]
    return {"title": title, "arxiv_id": arxiv_id, "candidates": ranked, "errors": errors}


@mcp.tool(annotations=READ_ONLY_WEB)
async def get_repo_health(repo: str, arxiv_id: str | None = None, title: str | None = None) -> dict:
    """Reproducibility signals for a repo: stars, license, recency, dependency files, weights, README links.

    Returns a 0-100 heuristic reproducibility score with a per-signal breakdown.

    Args:
        repo: 'owner/name' or a GitHub URL.
        arxiv_id: If given, checks whether the README links the paper.
        title: Paper title, used for the same check when there is no arXiv id.
    """
    client = GitHubClient()
    try:
        health = await client.repo_health(repo, arxiv_id=clean_arxiv_id(arxiv_id) if arxiv_id else None, title=title)
    finally:
        await client.aclose()
    return health.model_dump()


@mcp.tool(annotations=READ_ONLY_WEB)
async def read_repo_readme(repo: str, max_chars: int = 4000) -> dict:
    """Return the repository README (truncated)."""
    client = GitHubClient()
    try:
        text = await client.get_readme(repo)
    finally:
        await client.aclose()
    return {"repo": parse_repo(repo), "readme": text[:max_chars], "truncated": len(text) > max_chars}


@mcp.tool(annotations=READ_ONLY_WEB)
async def search_repositories(query: str, limit: int = 5) -> dict:
    """GitHub repository search (supports GitHub qualifiers like 'language:python' or 'in:readme')."""
    client = GitHubClient()
    try:
        return {"query": query, "repositories": await client.search_repositories(query, limit=max(1, min(limit, 20)))}
    finally:
        await client.aclose()


def main() -> None:
    run_server(mcp, "github_tool")


if __name__ == "__main__":
    main()
