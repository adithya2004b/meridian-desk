"""MCP server exposing Meridian Desk business capabilities."""

import argparse
import os
from pathlib import Path
from typing import Any
from mcp.types import CallToolResult, TextContent
from mcp import Client
from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.auth.middleware.auth_context import get_access_token

from desk import tools as business_tools


RESOURCE_URL = "http://127.0.0.1:8000"
ISSUER_URL = "https://meridian.local"


class EnvironmentTokenVerifier:
    """Verify two local bearer tokens supplied through environment variables."""

    async def verify_token(self, token: str) -> AccessToken | None:
        read_token = os.getenv("DESK_MCP_READ_TOKEN")
        write_token = os.getenv("DESK_MCP_WRITE_TOKEN")

        if read_token and token == read_token:
            scopes = ["desk:read"]
        elif write_token and token == write_token:
            scopes = ["desk:read", "desk:write"]
        else:
            return None

        return AccessToken(
            token=token,
            client_id="meridian-local-client",
            scopes=scopes,
            resource=RESOURCE_URL,
        )


def scope_error(required_scope: str) -> CallToolResult | None:
    access_token = get_access_token()

    if access_token is None:
        return None

    if required_scope not in access_token.scopes:
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=f"Forbidden: This operation requires the {required_scope} scope.",
                )
            ],
            isError=True,
        )

    return None


server = MCPServer(
    name="meridian-ops",
    version="0.1.0",
    instructions=(
        "Meridian Desk customer operations server. "
        "Use business tools to retrieve order, catalog, stock and policy information. "
        "Use draft_email only when explicitly asked to draft an email. "
        "Email drafts are saved locally and never sent."
    ),
    token_verifier=EnvironmentTokenVerifier(),
    auth=AuthSettings(
        issuer_url=ISSUER_URL,
        resource_server_url=RESOURCE_URL,
        required_scopes=["desk:read"],
        validate_token_resource=True,
    ),
)


# ------------------------------------------------------------------
# Business tools
# ------------------------------------------------------------------

@server.tool(name="get_order")
def get_order(order_id: str) -> dict[str, Any]:
    """Retrieve an order using its order ID."""
    denied = scope_error("desk:read")
    if denied:
        return denied
    return business_tools.get_order(order_id)


@server.tool(name="search_orders")
def search_orders(
    customer_name: str,
    min_delay_days: int | None = None,
) -> dict[str, Any]:
    """Find customer orders, optionally filtering delayed orders."""
    denied = scope_error("desk:read")
    if denied:
        return denied
    return business_tools.search_orders(
        customer_name=customer_name,
        min_delay_days=min_delay_days,
    )


@server.tool(name="search_catalog")
def search_catalog(
    query: str,
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Search the product catalog."""
    denied = scope_error("desk:read")
    if denied:
        return denied
    return business_tools.search_catalog(query=query, filters=filters)


@server.tool(name="check_stock")
def check_stock(sku: str) -> dict[str, Any]:
    """Check available stock for a product SKU."""
    denied = scope_error("desk:read")
    if denied:
        return denied
    return business_tools.check_stock(sku)


@server.tool(name="calculate")
def calculate(expression: str) -> dict[str, Any]:
    """Evaluate a supported arithmetic expression."""
    denied = scope_error("desk:read")
    if denied:
        return denied
    return business_tools.calculate(expression)


# ------------------------------------------------------------------
# Policy retrieval
# ------------------------------------------------------------------

_policy_retriever = None


def get_policy_retriever():
    """Reuse the dense policy retriever already used by the CLI."""
    global _policy_retriever

    if _policy_retriever is None:
        from desk.cli import DensePolicyRetriever
        from desk.vectorstore import ChromaStore, FastEmbedder

        store = ChromaStore()

        if store.count() == 0:
            raise RuntimeError(
                "Policy vector store is empty. Run 'desk ingest' first."
            )

        _policy_retriever = DensePolicyRetriever(store, FastEmbedder())

    return _policy_retriever


@server.tool(name="search_policies")
def search_policies(query: str) -> dict[str, Any]:
    """Search company policies using the existing policy retriever."""
    denied = scope_error("desk:read")
    if denied:
        return denied
    return business_tools.search_policies(
        query=query,
        retriever=get_policy_retriever(),
    )


# ------------------------------------------------------------------
# Email drafting
# ------------------------------------------------------------------

@server.tool(name="draft_email")
def draft_email(to: str, subject: str, body: str) -> dict[str, Any]:
    """Save an email draft locally. This tool never sends emails."""
    denied = scope_error("desk:write")
    if denied:
        return denied
    return business_tools.draft_email(to=to, subject=subject, body=body)


# ------------------------------------------------------------------
# Policy resources
# ------------------------------------------------------------------

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def register_policy_resource(policy_path: Path) -> None:
    """Register a policy Markdown file as a static MCP resource."""
    policy_name = policy_path.stem

    def read_policy() -> str:
        return policy_path.read_text(encoding="utf-8")

    server.resource(
        f"policy://{policy_name}",
        name=policy_name,
        description=f"Meridian Desk policy document: {policy_name}",
        mime_type="text/markdown",
    )(read_policy)


for policy_file in sorted(POLICY_DIR.glob("*.md")):
    register_policy_resource(policy_file)


# ------------------------------------------------------------------
# Prompt
# ------------------------------------------------------------------

@server.prompt(
    name="delay-apology",
    description="Draft a professional customer response about a shipping delay.",
)
def delay_apology(
    customer_name: str,
    order_id: str,
    expected_delivery: str,
) -> list[dict[str, str]]:
    """Generate a prompt for responding to a delayed-order customer."""
    return [
        {
            "role": "user",
            "content": (
                f"Draft a professional apology for {customer_name} "
                f"regarding the shipping delay for order {order_id}. "
                f"The expected delivery is {expected_delivery}. "
                "Be empathetic, concise, and transparent. "
                "Do not invent explanations or promises."
            ),
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Meridian Ops MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            stateless_http=True,
            json_response=True,
        )


if __name__ == "__main__":
    main()
