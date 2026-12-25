"""Central configuration, read from environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Port for each MCP server when running over streamable HTTP.
MCP_SERVER_PORTS: dict[str, int] = {
    "paper_search": 8101,
    "paper_reader": 8102,
    "citation_tool": 8103,
    "comparison_tool": 8104,
    "plot_tool": 8105,
    "github_tool": 8106,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8-sig", extra="ignore")

    # --- LLMs (any provider supported by langchain's init_chat_model) ---
    llm_model: str = "anthropic:claude-sonnet-5-5"
    """Model for planning, critique and writing."""
    llm_fast_model: str = "anthropic:claude-haiku-5-5"
    """Cheaper model for per-paper extraction and the GitHub agent."""
    llm_temperature: float | None = None
    """Unset = provider default (0 for Anthropic). Most OpenAI reasoning models reject anything but the default."""

    # --- External APIs ---
    semantic_scholar_api_key: str | None = None
    github_token: str | None = None
    http_timeout: float = 30.0
    user_agent: str = "ai-research-assistant/0.1 (mailto:you@example.com)"

    # --- Storage ---
    data_dir: Path = Path("data")

    # --- RAG ---
    embedding_backend: Literal["sentence-transformers", "hash"] = "sentence-transformers"
    """'hash' is a dependency-free embedder for tests and offline demos."""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 1200
    chunk_overlap: int = 200

    # --- MCP transport the agents use to reach the servers ---
    mcp_transport: Literal["http", "stdio"] = "http"
    mcp_host: str = "127.0.0.1"
    """Host the agents use to reach the servers. In docker-compose each server is its own service."""
    mcp_host_overrides: str = ""
    """Optional per-server hosts, e.g. 'paper_search=search,paper_reader=reader' (docker-compose)."""
    mcp_bind_host: str = "127.0.0.1"
    """Host the servers bind to. Use 0.0.0.0 inside containers."""
    mcp_in_process: bool = False
    """Run the MCP servers inside the API process (simplest single-process demo)."""

    # --- Voice input (local speech-to-text, needs the "voice" extra) ---
    stt_model: str = "base"
    """Whisper size: tiny, base, small, medium, large-v3. Bigger is more accurate, slower and needs more memory."""
    stt_device: Literal["cpu", "cuda", "auto"] = "cpu"
    stt_language: str = ""
    """Language code such as 'en'. Empty = detect it from each recording."""

    # --- Reading answers aloud (local text-to-speech, same extra) ---
    tts_voice: str = "af_heart"
    """A Kokoro voice. The first letter is the accent (a = American, b = British), the second f/m."""
    tts_speed: float = Field(1.0, ge=0.5, le=2.0)

    # --- API ---
    max_concurrent_jobs: int = 2
    approval_timeout_s: int = 3600

    # --- Pipeline ---
    max_papers: int = 6
    max_candidates: int = 40
    max_concurrency: int = 4
    max_review_revisions: int = 1

    @property
    def papers_dir(self) -> Path:
        return self.data_dir / "papers"

    @property
    def analyses_dir(self) -> Path:
        return self.data_dir / "analyses"

    @property
    def plots_dir(self) -> Path:
        return self.data_dir / "plots"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def host_for(self, server: str) -> str:
        overrides = dict(
            item.split("=", 1) for item in self.mcp_host_overrides.split(",") if "=" in item
        )
        return overrides.get(server, self.mcp_host)

    def ensure_dirs(self) -> None:
        for d in (self.papers_dir, self.analyses_dir, self.plots_dir, self.chroma_dir, self.jobs_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_env_file() -> str | None:
    """Put .env values into os.environ.

    pydantic-settings only reads .env for its own fields; provider SDKs (OpenAI, Anthropic,
    LangSmith) read their keys from real environment variables, so they need this.
    Searches from the current folder upwards. Real environment variables win over .env.
    utf-8-sig tolerates the byte-order mark some Windows editors add.
    """
    path = find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False, encoding="utf-8-sig")
    return path or None


@lru_cache
def get_settings() -> Settings:
    load_env_file()
    settings = Settings()
    settings.ensure_dirs()
    return settings
