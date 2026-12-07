"""Turn exceptions into messages that say what went wrong and how to fix it.

Async libraries (anyio, MCP) wrap errors in ExceptionGroups, which hides the real cause
behind "unhandled errors in a TaskGroup". This unwraps them first.
"""

from __future__ import annotations

import os

from research_assistant.config import MCP_SERVER_PORTS, get_settings

RESTART = "Then restart ra-api (Ctrl+C, then ra-api again)."


def leaf_exceptions(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for sub in exc.exceptions for leaf in leaf_exceptions(sub)]
    return [exc]


def _provider() -> str:
    return get_settings().llm_model.split(":", 1)[0]


def _hint(exc: BaseException) -> str | None:
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    provider = _provider()
    key_var = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(provider, f"the {provider} API key")

    if "missing credentials" in low or "api_key" in low and ("must be set" in low or "not set" in low or "missing" in low):
        return (f"No API key found for {provider}. Add {key_var}=... to the .env file in the folder where you start "
                f"ra-api (check with http://127.0.0.1:8000/health). {RESTART}")
    if "authentication" in low or "invalid x-api-key" in low or "incorrect api key" in low or "error code: 401" in low:
        return f"Your {provider} API key was rejected. Check {key_var} in .env for typos or extra spaces. {RESTART}"
    if ("model" in low and ("not found" in low or "does not exist" in low or "error code: 404" in low)) or "model_not_found" in low:
        return (f"The model name is not available to your {provider} account: LLM_MODEL={get_settings().llm_model}, "
                f"LLM_FAST_MODEL={get_settings().llm_fast_model}. Use a model listed in your {provider} dashboard. {RESTART}")
    if "insufficient_quota" in low or "credit balance" in low or "billing" in low:
        return f"Your {provider} account has no credit or hit its spending limit. Check billing in the {provider} dashboard."
    if "rate limit" in low or "error code: 429" in low:
        return f"{provider} rate limit reached. Wait a minute and retry, or use fewer papers."
    if any(f":{port}" in low for port in MCP_SERVER_PORTS.values()) or ("connect" in low and "mcp" in low):
        return ("Cannot reach the MCP servers. Either start them with ra-servers in another terminal, "
                f"or set MCP_IN_PROCESS=true in .env. {RESTART}")
    return None


def describe_error(exc: BaseException) -> str:
    leaves = leaf_exceptions(exc)
    for leaf in leaves:
        if hint := _hint(leaf):
            return f"{hint}\n\nDetails: {type(leaf).__name__}: {str(leaf)[:400]}"
    leaf = leaves[0]
    return f"{type(leaf).__name__}: {str(leaf)[:600]}"


def config_summary() -> dict:
    """Non-secret view of the active configuration, for /health and troubleshooting."""
    from research_assistant.config import load_env_file

    s = get_settings()
    return {
        "env_file": load_env_file(),
        "llm_model": s.llm_model,
        "llm_fast_model": s.llm_fast_model,
        "openai_api_key_set": bool(os.getenv("OPENAI_API_KEY")),
        "anthropic_api_key_set": bool(os.getenv("ANTHROPIC_API_KEY")),
        "semantic_scholar_api_key_set": bool(s.semantic_scholar_api_key),
        "mcp_in_process": s.mcp_in_process,
        "mcp_transport": s.mcp_transport,
        "embedding_backend": s.embedding_backend,
        "data_dir": str(s.data_dir.resolve()),
    }
