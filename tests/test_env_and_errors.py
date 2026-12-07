"""Regression tests: keys in .env must reach the provider SDKs, and errors must show their real cause."""

import os
import subprocess
import sys

import pytest

from research_assistant.errors import describe_error


def _run(tmp_path, env_text: str, code: str, bom: bool = False) -> subprocess.CompletedProcess:
    (tmp_path / ".env").write_text(env_text, encoding="utf-8-sig" if bom else "utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_MODEL")}
    env["DATA_DIR"] = str(tmp_path / "data")
    return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)


CHECK = """
import os
from research_assistant.agents.llm import get_llm
llm = get_llm("main")
print(os.environ["OPENAI_API_KEY"], llm.model_name)
"""


@pytest.mark.parametrize("bom", [False, True], ids=["plain", "windows-bom"])
def test_api_key_in_env_file_reaches_the_sdk(tmp_path, bom):
    pytest.importorskip("langchain_openai")
    out = _run(tmp_path, "OPENAI_API_KEY=sk-from-dotenv\nLLM_MODEL=openai:gpt-5.4\n", CHECK, bom=bom)
    assert out.returncode == 0, out.stderr[-1500:]
    assert out.stdout.split() == ["sk-from-dotenv", "gpt-5.4"]


def test_real_environment_variable_wins_over_env_file(tmp_path):
    pytest.importorskip("langchain_openai")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-file\nLLM_MODEL=openai:gpt-5.4\n")
    env = {**os.environ, "OPENAI_API_KEY": "from-shell", "DATA_DIR": str(tmp_path / "d")}
    out = subprocess.run([sys.executable, "-c", CHECK], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.stdout.split()[0] == "from-shell", out.stderr[-800:]


def test_task_group_errors_are_unwrapped_with_a_fix(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai:gpt-5.4")
    from research_assistant import config
    config.get_settings.cache_clear()
    inner = RuntimeError("Missing credentials. Please pass an `api_key` or set the `OPENAI_API_KEY` environment variable.")
    wrapped = ExceptionGroup("unhandled errors in a TaskGroup", [ExceptionGroup("nested", [inner])])
    msg = describe_error(wrapped)
    assert msg.startswith("No API key found for openai. Add OPENAI_API_KEY=")
    assert "TaskGroup" not in msg


def test_other_errors_get_specific_hints():
    assert "rejected" in describe_error(RuntimeError("Error code: 401 - Incorrect API key provided"))
    assert "model name" in describe_error(RuntimeError("Error code: 404 - The model `gpt-9` does not exist"))
    assert "MCP servers" in describe_error(ConnectionError("All connection attempts failed: 127.0.0.1:8101"))
    assert describe_error(ValueError("something else")) == "ValueError: something else"
