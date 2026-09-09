"""Serve one of the two MCP servers over stdio.

    python -m alphadesk.mcp_servers.runner data
    python -m alphadesk.mcp_servers.runner desk

Register with an MCP client (Claude Desktop, Claude Code) as:

    {"command": "python", "args": ["-m", "alphadesk.mcp_servers.runner", "data"]}

The data server is read-only and needs nothing. The desk server touches the
store and portfolio, so it binds those on startup.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import sys

from alphadesk.config import settings
from alphadesk.mcp_servers.handlers import HANDLERS, bind_desk, missing_handlers
from alphadesk.mcp_servers.registry import DATA, DESK, SERVERS

log = logging.getLogger(__name__)

ALIASES = {"data": DATA, DATA: DATA, "desk": DESK, DESK: DESK}


async def dispatch(qualified: str, arguments: dict) -> dict:
    """Call one tool by its qualified name, awaiting async handlers under a
    per-call deadline (AG-4).

    Only the whole-agent deadline existed before this: an external MCP client
    (Claude Desktop, Claude Code) calling a single slow tool - a vendor outage
    inside `research.fetch_document`, say - had nothing bounding that one call,
    only whatever timeout the tool happened to implement internally, if any.
    """
    handler = HANDLERS.get(qualified)
    if handler is None:
        raise ValueError(f"no handler for '{qualified}'")

    clean = {k: v for k, v in (arguments or {}).items() if v not in (None, "")}
    result = handler(**clean)
    if inspect.isawaitable(result):
        try:
            result = await asyncio.wait_for(result, timeout=settings.mcp_tool_timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"{qualified} exceeded its {settings.mcp_tool_timeout_seconds:.0f}s budget"
            ) from exc
    return result


async def _bind_desk_dependencies() -> None:
    from alphadesk.data.store import get_store
    from alphadesk.services.portfolio import PortfolioService

    store = await get_store(settings.database_url)
    bind_desk(store=store, portfolio=PortfolioService(store))
    log.info("desk server bound to %s store", store.kind)


async def serve(server_name: str) -> None:  # pragma: no cover - needs an MCP client
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool

    spec = SERVERS[server_name]
    if server_name == DESK:
        await _bind_desk_dependencies()

    server = Server(spec.name)

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(name=t.qualified, description=t.description, inputSchema=t.json_schema())
            for t in spec.tools
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        try:
            result = await dispatch(name, arguments)
        except Exception as exc:
            log.exception("tool %s failed", name)
            result = {"error": str(exc), "tool": name}
        return [TextContent(type="text", text=json.dumps(result, default=str, indent=2))]

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main() -> None:  # pragma: no cover
    logging.basicConfig(level=settings.log_level, stream=sys.stderr)

    which = (sys.argv[1] if len(sys.argv) > 1 else "data").lower()
    if which not in ALIASES:
        sys.exit(f"unknown server '{which}' - expected 'data' or 'desk'")

    gaps = missing_handlers()
    if gaps:
        sys.exit(f"refusing to start: declared tools with no handler: {gaps}")

    asyncio.run(serve(ALIASES[which]))


if __name__ == "__main__":  # pragma: no cover
    main()
