"""Read-only MCP tools and authenticated stateless HTTP transport."""
from __future__ import annotations

import hmac
import os
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field


Query = Annotated[str, Field(min_length=1, max_length=2048)]
Filter = Annotated[str, Field(min_length=1, max_length=200)]
Identifier = Annotated[str, Field(min_length=1, max_length=256)]
SearchLimit = Annotated[int, Field(ge=1, le=10, strict=True)]
ReadLimit = Annotated[int, Field(ge=1, le=5, strict=True)]
Offset = Annotated[int, Field(ge=0, le=10_000_000, strict=True)]


def _query(value: str) -> str:
    value = value.strip()
    if not value or any(ord(c) < 32 for c in value):
        raise ValueError("query must contain visible text without control characters")
    return value


def build_server(index_dir, embedder=None, **settings):
    """Load immutable knowledge once and register the six read-only tools."""
    from .retrieval import HybridKnowledge

    knowledge = HybridKnowledge(index_dir, embedder=embedder)
    server = FastMCP("sales5-hybrid", **settings)
    annotations = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                  idempotentHint=True, openWorldHint=False)

    @server.tool(annotations=annotations)
    def get_hybrid_coverage() -> dict:
        """Inspect snapshot, extraction limitations, and product-card vector coverage first."""
        return knowledge.coverage()

    @server.tool(annotations=annotations)
    def search_hybrid_products(query: Query, category: Filter | None = None,
                               brand: Filter | None = None, limit: SearchLimit = 5,
                               mode: Literal["hybrid", "lexical", "vector"] = "hybrid") -> dict:
        """Search product cards with lexical/vector fusion; verify cited evidence before claims."""
        return knowledge.search(_query(query), category=category, brand=brand, limit=limit, mode=mode)

    @server.tool(annotations=annotations)
    def search_hybrid_applications(query: Query, category: Filter | None = None,
                                   brand: Filter | None = None, limit: SearchLimit = 5,
                                   mode: Literal["hybrid", "lexical", "vector"] = "hybrid") -> dict:
        """Find product-card application evidence; similarity does not prove applicability."""
        return knowledge.search(_query(query), category=category, brand=brand, limit=limit, mode=mode)

    @server.tool(annotations=annotations)
    def get_hybrid_product(product_id: Identifier) -> dict:
        """Read one registered published product card, preserving its provenance and conditions."""
        return knowledge.product(_query(product_id))

    @server.tool(annotations=annotations)
    def search_hybrid_sources(query: Query, category: Filter | None = None,
                              brand: Filter | None = None, limit: SearchLimit = 5) -> dict:
        """Search the complete evidence snapshot using full-text retrieval."""
        return knowledge.search_sources(_query(query), category=category, brand=brand, limit=limit)

    @server.tool(annotations=annotations)
    def read_hybrid_source(source_id: Identifier, locator: Identifier | None = None,
                           offset: Offset = 0, limit: ReadLimit = 3, char_offset: Offset = 0) -> dict:
        """Read bounded registered source evidence by source ID and page/sheet/slide/line locator."""
        return knowledge.read_source(_query(source_id), locator=locator, offset=offset,
                                     limit=limit, char_offset=char_offset)

    return server


class _BearerAuth:
    def __init__(self, app, token: str):
        self.app = app
        self.expected = ("Bearer " + token).encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = [value for key, value in scope["headers"] if key.lower() == b"authorization"]
            if len(headers) != 1 or not hmac.compare_digest(headers[0], self.expected):
                body = b'{"error":"unauthorized"}'
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"www-authenticate", b"Bearer"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def build_http_app(index_dir, token=None, embedder=None, allowed_hosts=None, allowed_origins=None):
    """Create an authenticated ASGI app; refuse invalid credentials before loading data."""
    token = os.environ.get("SALES5_HYBRID_TOKEN") if token is None else token
    if not isinstance(token, str) or len(token) < 32 or any(not 33 <= ord(c) <= 126 for c in token):
        raise ValueError("HTTP token must contain at least 32 visible ASCII characters")
    protection = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts if allowed_hosts is not None else ["127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=allowed_origins if allowed_origins is not None else [
            "http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
    )
    server = build_server(index_dir, embedder=embedder, stateless_http=True,
                          json_response=True, transport_security=protection)
    return _BearerAuth(server.streamable_http_app(), token)
