"""MCP client management and dynamic tool discovery."""

import json
import os
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
import httpx2

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "mcp_servers.json"


def load_server_config(config_path=DEFAULT_CONFIG_PATH):
    """Load MCP server definitions from JSON configuration."""
    path = Path(config_path)

    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load MCP configuration: {exc}") from exc

    servers = config.get("mcpServers")
    if not isinstance(servers, dict) or not servers:
        raise ValueError("Configuration must contain a non-empty mcpServers object.")

    return servers


class MCPToolRegistry:
    """Connect to MCP servers and expose their tools to the agent."""

    def __init__(self, config_path=DEFAULT_CONFIG_PATH):
        self.config_path = config_path
        self._stack = None
        self.clients = {}
        self.catalog = []
        self.definitions_by_name = {}

    async def __aenter__(self):
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()

        try:
            servers = load_server_config(self.config_path)

            for server_name, settings in servers.items():
                transport = settings.get("transport", "stdio")

                if transport == "stdio":
                    params = StdioServerParameters(
                        command=settings["command"],
                        args=settings.get("args", []),
                        env=settings.get("env"),
                        cwd=settings.get("cwd"),
                    )
                    connection = stdio_client(params)

                elif transport == "streamable-http":
                    headers = {}
                    token_env = settings.get("auth_token_env")

                    if token_env:
                        token = os.environ.get(token_env)
                        if not token:
                            raise ValueError(
                                f"Environment variable '{token_env}' "
                                f"not set for server '{server_name}'."
                            )
                        headers["Authorization"] = f"Bearer {token}"

                    http_client = httpx2.AsyncClient(headers=headers)
                    await self._stack.enter_async_context(http_client)

                    connection = streamable_http_client(
                        settings["url"],
                        http_client=http_client,
                    )

                else:
                    raise ValueError(
                        f"Unsupported transport '{transport}' for "
                        f"server '{server_name}'."
                    )

                client = await self._stack.enter_async_context(
                    Client(connection)
                )

                result = await client.list_tools()

                for tool in result.tools:
                    if tool.name in self.clients:
                        raise ValueError(
                            f"Duplicate MCP tool name discovered: {tool.name}"
                        )

                    self.clients[tool.name] = client

                    self.catalog.append({
                        "name": tool.name,
                        "description": tool.description or "",
                    })

                    self.definitions_by_name[tool.name] = {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.input_schema,
                        "strict": False,
                    }

            return self

        except Exception:
            await self._stack.aclose()
            raise

    def search_tools(self, query):
        """Find tools by matching their names and descriptions."""
        query_terms = query.strip().lower().split()

        if not query_terms:
            return []

        matches = []
        for tool in self.catalog:
            searchable = f"{tool['name']} {tool['description']}".lower()

            if all(term in searchable for term in query_terms):
                matches.append(tool)

        return matches

    def get_tool_definition(self, name):
        """Return the full schema for one discovered tool."""
        return self.definitions_by_name.get(name)

    async def call_tool(self, name, arguments):
        """Execute a discovered tool on its owning MCP server."""
        client = self.clients.get(name)

        if client is None:
            raise ValueError(f"Unknown MCP tool: {name}")

        return await client.call_tool(name, arguments=arguments)

    async def __aexit__(self, exc_type, exc_value, traceback):
        return await self._stack.__aexit__(
            exc_type, exc_value, traceback
        )
