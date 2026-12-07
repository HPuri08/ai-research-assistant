"""LLM factory. Any provider supported by LangChain's init_chat_model works, e.g.
LLM_MODEL=anthropic:claude-sonnet-5-5, openai:gpt-5.4, ollama:qwen3:14b
"""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from research_assistant.config import get_settings


def get_llm(kind: str = "main") -> BaseChatModel:
    settings = get_settings()
    model = settings.llm_model if kind == "main" else settings.llm_fast_model
    kwargs: dict = {}
    if settings.llm_temperature is not None:
        kwargs["temperature"] = settings.llm_temperature
    if model.startswith("anthropic:"):
        kwargs.setdefault("temperature", 0.0)
        kwargs |= {"max_tokens": 8192 if kind == "main" else 4096, "max_retries": 3, "timeout": 180}
    elif model.startswith("openai:"):
        # No max_tokens: OpenAI reasoning models count hidden reasoning tokens toward the limit,
        # so a low cap can cut off the answer. No temperature unless set (see config).
        kwargs |= {"max_retries": 3, "timeout": 300}
    return init_chat_model(model, **kwargs)


def message_text(message: BaseMessage) -> str:
    """Text of a model response (handles both string and content-block responses)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
