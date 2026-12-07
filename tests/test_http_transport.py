"""Integration: start real MCP servers over streamable HTTP and connect via langchain-mcp-adapters."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import pytest

from research_assistant.agents.mcp_client import SERVERS, build_connections, open_research_tools
from research_assistant.config import MCP_SERVER_PORTS, get_settings

pytestmark = pytest.mark.asyncio


def _wait_for_port(port: int, timeout: float = 30) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.3)
    raise TimeoutError(f"port {port} did not open")


@pytest.fixture
def http_servers(tmp_path):
    env = {**os.environ, "DATA_DIR": str(tmp_path / "data"), "EMBEDDING_BACKEND": "hash"}
    procs = [
        subprocess.Popen([sys.executable, "-m", f"research_assistant.mcp_servers.{name}", "--transport", "http"],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for name in SERVERS
    ]
    try:
        for port in MCP_SERVER_PORTS.values():
            _wait_for_port(port)
        yield
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)


async def test_agents_reach_servers_over_http(http_servers):
    assert build_connections(get_settings())["paper_reader"]["url"] == "http://127.0.0.1:8102/mcp"
    async with open_research_tools() as tools:
        assert (await tools.call("paper_reader", "list_ingested_papers")) == {"papers": []}
        plot = await tools.call("plot_tool", "plot_custom", {"labels": ["a", "b"], "values": [1, 2], "title": "t"})
        assert plot["path"].endswith(".png")

        lc_tools = await tools.langchain_tools("paper_search")
        assert {t.name for t in lc_tools} == {"search_papers", "get_paper"}
        github = await tools.langchain_tools("github_tool", ["get_repo_health"])
        assert [t.name for t in github] == ["get_repo_health"]
        assert "repo" in github[0].args
