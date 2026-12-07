"""Shared setup for all MCP servers: construction, CLI, transports."""

from __future__ import annotations

import argparse
import logging

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from research_assistant.config import MCP_SERVER_PORTS, get_settings

READ_ONLY_WEB = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
READ_ONLY_LOCAL = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITES_LOCAL = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def create_server(name: str, instructions: str) -> FastMCP:
    settings = get_settings()
    return FastMCP(
        name,
        instructions=instructions,
        host=settings.mcp_bind_host,
        port=MCP_SERVER_PORTS[name],
    )


def run_server(mcp: FastMCP, name: str) -> None:
    """CLI entry point: `python -m research_assistant.mcp_servers.<name> [--transport stdio|http]`.

    stdio is what Claude Desktop / MCP Inspector use; http (streamable HTTP) is what the
    agents use in development and docker-compose.
    """
    parser = argparse.ArgumentParser(description=f"{name} MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--port", type=int, default=MCP_SERVER_PORTS[name])
    parser.add_argument("--host", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [{name}] %(levelname)s %(message)s")
    if args.transport == "http":
        mcp.settings.port = args.port
        if args.host:
            mcp.settings.host = args.host
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
