"""LLM factory: provider-specific settings that avoid known API errors."""

import pytest

from research_assistant import config
from research_assistant.agents.llm import get_llm


def _llm(monkeypatch, model, **env):
    monkeypatch.setenv("LLM_MODEL", model)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    config.get_settings.cache_clear()
    return get_llm("main")


def test_openai_gets_no_temperature_or_token_cap(monkeypatch):
    pytest.importorskip("langchain_openai")
    llm = _llm(monkeypatch, "openai:gpt-6.2-sol", OPENAI_API_KEY="sk-test")
    assert llm.model_name == "gpt-6.2-sol"
    assert llm.temperature is None  # newer reasoning models reject temperature=0
    assert llm.max_tokens is None   # reasoning tokens count toward the cap


def test_openai_temperature_when_explicitly_set(monkeypatch):
    pytest.importorskip("langchain_openai")
    llm = _llm(monkeypatch, "openai:gpt-4.1", OPENAI_API_KEY="sk-test", LLM_TEMPERATURE="0.2")
    assert llm.temperature == 0.2


def test_anthropic_defaults(monkeypatch):
    llm = _llm(monkeypatch, "anthropic:claude-sonnet-5-5", ANTHROPIC_API_KEY="sk-ant-test")
    assert llm.temperature == 0.0 and llm.max_tokens == 8192
