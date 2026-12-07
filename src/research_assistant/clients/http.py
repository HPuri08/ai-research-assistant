"""Shared async HTTP helpers: polite rate limiting and retry with backoff."""

from __future__ import annotations

import asyncio
import logging
import random
import time

import httpx

from research_assistant.config import get_settings

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class RateLimiter:
    """Ensures at least `min_interval` seconds between requests (per process)."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def wait(self) -> None:
        async with self._lock:
            delay = self._last + self.min_interval - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._last = time.monotonic()


class APIError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    limiter: RateLimiter | None = None,
    max_retries: int = 4,
    **kwargs,
) -> httpx.Response:
    """HTTP request that retries on 429/5xx and network errors with exponential backoff + jitter.

    Honours `Retry-After` when the server sends it.
    """
    for attempt in range(max_retries + 1):
        if limiter:
            await limiter.wait()
        try:
            resp = await client.request(method, url, **kwargs)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            if attempt == max_retries:
                raise APIError(f"Network error calling {url}: {exc}") from exc
            await asyncio.sleep(_backoff(attempt))
            continue

        if resp.status_code in RETRY_STATUS and attempt < max_retries:
            retry_after = resp.headers.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else _backoff(attempt)
            log.warning("HTTP %s from %s, retrying in %.1fs", resp.status_code, url, delay)
            await asyncio.sleep(min(delay, 30))
            continue

        if resp.status_code >= 400:
            raise APIError(f"HTTP {resp.status_code} from {url}: {resp.text[:300]}", resp.status_code)
        return resp

    raise APIError(f"Gave up on {url} after {max_retries} retries")  # pragma: no cover


def _backoff(attempt: int) -> float:
    return min(2**attempt, 16) + random.uniform(0, 0.5)


def make_client(**kwargs) -> httpx.AsyncClient:
    settings = get_settings()
    headers = {"User-Agent": settings.user_agent, **kwargs.pop("headers", {})}
    return httpx.AsyncClient(
        timeout=settings.http_timeout, follow_redirects=True, headers=headers, **kwargs
    )
