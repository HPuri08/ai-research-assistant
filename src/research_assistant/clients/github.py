"""GitHub REST client plus a transparent reproducibility heuristic.

Unauthenticated search is limited to 10 requests/minute; set GITHUB_TOKEN for 30/minute.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

import httpx

from research_assistant.clients.http import RateLimiter, make_client, request_with_retry
from research_assistant.config import get_settings
from research_assistant.models import RepoHealth

API = "https://api.github.com"
DEPENDENCY_FILES = {
    "requirements.txt", "environment.yml", "environment.yaml", "setup.py", "pyproject.toml",
    "setup.cfg", "pipfile", "poetry.lock", "conda.yaml", "package.json", "cargo.toml",
}
_search_limiter_auth = RateLimiter(2.0)
_search_limiter_anon = RateLimiter(6.0)

WEIGHTS_RE = re.compile(
    r"(pre-?trained (weights|models|checkpoints)|checkpoint|huggingface\.co/|model zoo|download (the )?weights)",
    re.I,
)


def parse_repo(ref: str) -> str:
    """'https://github.com/owner/name/tree/main' or 'owner/name' -> 'owner/name'."""
    ref = ref.strip().rstrip(".,;:)]}>'\"").removesuffix(".git")
    m = re.search(r"github\.com/([^/\s]+)/([^/\s#?]+)", ref)
    if m:
        return f"{m.group(1)}/{m.group(2).rstrip('.,;:)]}>')}"
    if re.fullmatch(r"[\w.-]+/[\w.-]+", ref):
        return ref
    raise ValueError(f"Not a GitHub repository reference: {ref!r}")


def score_repo(
    *,
    stars: int,
    license: str | None,
    last_push: str | None,
    archived: bool,
    has_dependency_file: bool,
    has_dockerfile: bool,
    readme_mentions_paper: bool,
    mentions_pretrained_weights: bool,
    readme_length: int,
    now: datetime | None = None,
) -> tuple[int, dict[str, int]]:
    """Return (score 0-100, breakdown). Deliberately simple and explainable."""
    now = now or datetime.now(UTC)
    b: dict[str, int] = {}
    b["dependency_file"] = 20 if has_dependency_file else 0
    b["readme_quality"] = 15 if readme_length > 1500 else 8 if readme_length > 300 else 0
    b["links_to_paper"] = 15 if readme_mentions_paper else 0
    b["pretrained_weights"] = 15 if mentions_pretrained_weights else 0
    b["license"] = 10 if license and license.upper() not in {"NOASSERTION", "OTHER"} else 0
    b["docker"] = 5 if has_dockerfile else 0
    b["community"] = 10 if stars >= 500 else 6 if stars >= 50 else 2 if stars >= 5 else 0
    recency = 0
    if last_push:
        age_days = (now - datetime.fromisoformat(last_push.replace("Z", "+00:00"))).days
        recency = 10 if age_days < 365 else 5 if age_days < 3 * 365 else 0
    b["maintenance"] = 0 if archived else recency
    return min(sum(b.values()), 100), b


class GitHubClient:
    def __init__(self, client: httpx.AsyncClient | None = None):
        settings = get_settings()
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if settings.github_token:
            headers["Authorization"] = f"Bearer {settings.github_token}"
        self._client = client or make_client(headers=headers)
        self._search_limiter = _search_limiter_auth if settings.github_token else _search_limiter_anon

    async def search_repositories(self, query: str, limit: int = 5, sort: str | None = "stars") -> list[dict]:
        """sort="stars" puts popular repos first; sort=None is GitHub's best match, which finds a paper's
        own repo by its title far better (sorting by stars favours awesome-lists that cite everything)."""
        params = {"q": query, "per_page": limit, **({"sort": sort, "order": "desc"} if sort else {})}
        resp = await request_with_retry(
            self._client, "GET", f"{API}/search/repositories", params=params, limiter=self._search_limiter,
        )
        return [
            {
                "repo": item["full_name"],
                "url": item["html_url"],
                "description": item.get("description") or "",
                "stars": item.get("stargazers_count", 0),
                "last_push": item.get("pushed_at"),
            }
            for item in resp.json().get("items", [])
        ]

    async def get_readme(self, repo: str) -> str:
        try:
            resp = await request_with_retry(
                self._client, "GET", f"{API}/repos/{parse_repo(repo)}/readme",
                headers={"Accept": "application/vnd.github.raw+json"}, max_retries=1,
            )
            return resp.text
        except Exception:
            return ""

    async def list_root_files(self, repo: str) -> list[str]:
        try:
            resp = await request_with_retry(
                self._client, "GET", f"{API}/repos/{parse_repo(repo)}/contents/", max_retries=1
            )
            return [item["name"] for item in resp.json() if isinstance(item, dict)]
        except Exception:
            return []

    async def repo_health(self, repo: str, arxiv_id: str | None = None, title: str | None = None) -> RepoHealth:
        repo = parse_repo(repo)
        meta = (await request_with_retry(self._client, "GET", f"{API}/repos/{repo}")).json()
        readme = await self.get_readme(repo)
        files = {f.lower() for f in await self.list_root_files(repo)}

        mentions = False
        if arxiv_id and arxiv_id in readme:
            mentions = True
        elif title and len(title) > 15 and title.lower()[:60] in readme.lower():
            mentions = True

        license_id = (meta.get("license") or {}).get("spdx_id")
        kwargs = dict(
            stars=meta.get("stargazers_count", 0),
            license=license_id,
            last_push=meta.get("pushed_at"),
            archived=bool(meta.get("archived")),
            has_dependency_file=bool(files & DEPENDENCY_FILES),
            has_dockerfile="dockerfile" in files,
            readme_mentions_paper=mentions,
            mentions_pretrained_weights=bool(WEIGHTS_RE.search(readme)),
        )
        score, breakdown = score_repo(**kwargs, readme_length=len(readme))
        return RepoHealth(
            repo=meta.get("full_name") or repo,  # the current name: GitHub redirects moved/renamed repos
            url=meta.get("html_url", f"https://github.com/{repo}"),
            forks=meta.get("forks_count", 0),
            open_issues=meta.get("open_issues_count", 0),
            reproducibility_score=score,
            score_breakdown=breakdown,
            **kwargs,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
