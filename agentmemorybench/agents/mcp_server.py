"""Expose the live worker tools of one AgentRL session over loopback MCP."""

import asyncio
import secrets
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Thread

import uvicorn
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import TextContent, Tool
from starlette.responses import Response

from ..environments import Session
from ..environments.session import tool_observations


@contextmanager
def serve_tools(session: Session) -> Iterator[str]:
    tools = [
        Tool(name=f["name"], description=f.get("description"), inputSchema=f["parameters"])
        for f in (tool["function"] for tool in session.tools)
    ]

    async def list_tools() -> list[Tool]:
        return tools

    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        # The synchronous worker call serializes actions in this episode's server thread.
        step = session.call_tool(name, **arguments)
        if step.finish:
            # The terminal payload may include the label and reference SQL.
            return [TextContent(type="text", text="Episode finished. Stop calling tools.")]
        return [
            TextContent(type="text", text=m["content"])
            for m in tool_observations(session.turns[-1])
        ]

    if hasattr(Server, "list_tools"):
        server = Server("amb")
        server.list_tools()(list_tools)
        server.call_tool()(call_tool)
    else:
        # ReMe 0.4.3 requires the MCP 2 constructor API.
        from mcp.types import CallToolResult, ListToolsResult
        from jsonschema import ValidationError, validate

        async def listed(ctx, params):
            return ListToolsResult(tools=tools)

        async def called(ctx, params):
            args = params.arguments or {}
            try:
                validate(args, schemas[params.name])
                return CallToolResult(content=await call_tool(params.name, args))
            except (ValidationError, KeyError, RuntimeError, ValueError) as exc:
                return CallToolResult(
                    is_error=True, content=[TextContent(type="text", text=str(exc))]
                )

        schemas = {t.name: t.input_schema for t in tools}
        server = Server(
            "amb", on_list_tools=listed, on_call_tool=called, get_tool_input_schema=schemas.get
        )

    manager = StreamableHTTPSessionManager(server, stateless=True, json_response=True)
    path = "/mcp/" + secrets.token_urlsafe(24)

    async def app(scope, receive, send):
        if scope["path"] != path:
            await Response(status_code=404)(scope, receive, send)
            return
        await manager.handle_request(scope, receive, send)

    config = uvicorn.Config(app, lifespan="off", ws="none", access_log=False, log_level="warning")
    http = uvicorn.Server(config)

    async def serve():
        async with manager.run():
            await http.serve(sockets=[sock])

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        thread = Thread(target=asyncio.run, args=(serve(),))
        thread.start()
        try:
            yield f"http://127.0.0.1:{sock.getsockname()[1]}{path}"
        finally:
            http.should_exit = True
            thread.join()
