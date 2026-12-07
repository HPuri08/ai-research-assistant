"""Connects the agents to the MCP servers.

`ResearchTools` keeps one MCP session per server open for the lifetime of a research job and
offers two views of the same servers:
  - call(server, tool, args) -> dict   for deterministic pipeline steps
  - langchain_tools(server)            LangChain tools for the autonomous (ReAct) agents

Production uses streamable HTTP (or stdio) via langchain-mcp-adapters; tests plug in
in-memory sessions to the same server objects, so both run exactly the same code.
"""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession

from research_assistant.config import MCP_SERVER_PORTS, Settings, get_settings

SERVERS = tuple(MCP_SERVER_PORTS)


class ToolCallError(RuntimeError):
    pass


def build_connections(settings: Settings | None = None) -> dict[str, dict]:
    settings = settings or get_settings()
    if settings.mcp_transport == "stdio":
        return {
            name: {"transport": "stdio", "command": sys.executable,
                   "args": ["-m", f"research_assistant.mcp_servers.{name}", "--transport", "stdio"]}
            for name in SERVERS
        }
    return {
        name: {"transport": "streamable_http", "url": f"http://{settings.host_for(name)}:{port}/mcp", "timeout": 120}
        for name, port in MCP_SERVER_PORTS.items()
    }


def parse_result(result) -> Any:
    """CallToolResult -> python data. Raises ToolCallError if the tool reported an error."""
    texts = [c.text for c in result.content if getattr(c, "type", None) == "text"]
    if result.isError:
        raise ToolCallError(" ".join(texts) or "tool error")
    if result.structuredContent is not None:
        sc = result.structuredContent
        return sc["result"] if isinstance(sc, dict) and set(sc) == {"result"} else sc
    for text in reversed(texts):  # e.g. plot tools: [image, json-text]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            continue
    return {"text": "\n".join(texts)}


class ResearchTools:
    def __init__(self, sessions: dict[str, ClientSession]):
        self.sessions = sessions
        self._lc_cache: dict[str, list[BaseTool]] = {}

    async def call(self, server: str, tool: str, args: dict | None = None) -> Any:
        try:
            result = await self.sessions[server].call_tool(tool, args or {})
        except ToolCallError:
            raise
        except Exception as exc:
            raise ToolCallError(f"{server}.{tool} failed: {exc}") from exc
        return parse_result(result)

    async def langchain_tools(self, server: str, names: list[str] | None = None) -> list[BaseTool]:
        if server not in self._lc_cache:
            self._lc_cache[server] = await load_mcp_tools(self.sessions[server], server_name=server)
        tools = self._lc_cache[server]
        return [t for t in tools if not names or t.name in names]


@asynccontextmanager
async def open_research_tools(connections: dict[str, dict] | None = None) -> AsyncIterator[ResearchTools]:
    """Open sessions to all MCP servers (HTTP/stdio)."""
    client = MultiServerMCPClient(connections or build_connections())
    async with AsyncExitStack() as stack:
        sessions = {name: await stack.enter_async_context(client.session(name)) for name in SERVERS}
        yield ResearchTools(sessions)


@asynccontextmanager
async def open_inmemory_tools() -> AsyncIterator[ResearchTools]:
    """Connect to the server objects in-process (tests, notebooks, single-process demo)."""
    from mcp.shared.memory import create_connected_server_and_client_session as connect

    from research_assistant.mcp_servers import (
        citation_tool,
        comparison_tool,
        github_tool,
        paper_reader,
        paper_search,
        plot_tool,
    )
    modules = {"paper_search": paper_search, "paper_reader": paper_reader, "citation_tool": citation_tool,
               "comparison_tool": comparison_tool, "plot_tool": plot_tool, "github_tool": github_tool}
    async with AsyncExitStack() as stack:
        sessions = {name: await stack.enter_async_context(connect(m.mcp)) for name, m in modules.items()}
        yield ResearchTools(sessions)
