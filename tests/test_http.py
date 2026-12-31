import asyncio
import importlib
import json
import sqlite3

import pytest
from test_index import publication


class BoundaryEmbedder:
    identity = "http-test-boundary-v1"
    dimension = 2

    def embed_documents(self, texts):
        import numpy as np
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.mark.parametrize("token", [None, "", "short", "a" * 31, "a" * 31 + " ", "中" * 32, "a" * 31 + "\n"])
def test_http_refuses_missing_short_or_nonvisible_token_before_index_load(tmp_path, monkeypatch, token):
    monkeypatch.delenv("SALES5_HYBRID_TOKEN", raising=False)
    with pytest.raises(ValueError, match="token|Token"):
        importlib.import_module("sales5_hybrid.server").build_http_app(tmp_path, token=token)


def test_http_auth_host_origin_and_tool_boundaries(publication):
    from starlette.testclient import TestClient
    from sales5_hybrid.index import build_snapshot
    from sales5_hybrid.vectors import build_vectors
    from sales5_hybrid.server import build_http_app

    db, cards, index, _ = publication
    with sqlite3.connect(db) as connection:
        connection.execute("ALTER TABLE sources ADD COLUMN document_type TEXT DEFAULT 'pdf'")
    embedder = BoundaryEmbedder()
    build_snapshot(db, cards, index)
    build_vectors(index, embedder)
    token = "x" * 40
    app = build_http_app(index, token=token, embedder=embedder,
                         allowed_hosts=["testserver"], allowed_origins=["https://trusted.example"])
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "search_hybrid_products", "arguments": {"query": "671A"}}}
    headers = {"Accept": "application/json, text/event-stream"}
    with TestClient(app) as client:
        assert client.post("/mcp", json=body, headers=headers).status_code == 401
        assert client.post("/mcp", json=body, headers={**headers, "Authorization": "Bearer " + "z" * 40}).status_code == 401
        auth = {**headers, "Authorization": "Bearer " + token}
        assert client.post("/mcp", json=body, headers={**auth, "Host": "evil.example"}).status_code == 421
        assert client.post("/mcp", json=body, headers={**auth, "Origin": "https://evil.example"}).status_code == 403
        response = client.post("/mcp", json=body, headers={**auth, "Origin": "https://trusted.example"})
        assert response.status_code == 200, response.text
        data = response.json()["result"]
        assert not data.get("isError")
        assert "bristol-671a" in json.dumps(data)
        for arguments in ({"query": " "}, {"query": "x" * 2049}, {"query": "671A", "limit": 11},
                          {"query": "671A", "limit": 0}, {"query": "671A", "limit": True},
                          {"query": "671A", "mode": "unknown"}):
            body["params"]["arguments"] = arguments
            response = client.post("/mcp", json=body, headers=auth)
            assert response.json()["result"]["isError"] is True
        body["params"] = {"name": "read_hybrid_source", "arguments": {"source_id": "../secret"}}
        response = client.post("/mcp", json=body, headers=auth)
        assert "Z:/unavailable" not in response.text
        invalid_result = response.json()["result"]
        assert not invalid_result.get("isError"), invalid_result
        rejected = invalid_result.get("structuredContent") or json.loads(invalid_result["content"][0]["text"])
        assert rejected["ok"] is False and "chunks" not in rejected
        for arguments in ({"source_id": "src-1", "limit": 6}, {"source_id": "src-1", "offset": -1},
                          {"source_id": "src-1", "char_offset": -1}):
            body["params"]["arguments"] = arguments
            response = client.post("/mcp", json=body, headers=auth)
            assert response.json()["result"]["isError"] is True


def test_http_can_continue_within_a_long_registered_evidence_chunk(publication):
    from starlette.testclient import TestClient
    from sales5_hybrid.index import build_snapshot
    from sales5_hybrid.vectors import build_vectors
    from sales5_hybrid.server import build_http_app

    db, cards, index, _ = publication
    text = "671A wavelength accuracy " + "x" * 4975
    assert len(text) == 5000
    with sqlite3.connect(db) as connection:
        connection.execute("ALTER TABLE sources ADD COLUMN document_type TEXT DEFAULT 'pdf'")
        connection.execute("UPDATE chunks SET text=? WHERE id=1", (text,))
    build_snapshot(db, cards, index)
    embedder = BoundaryEmbedder()
    build_vectors(index, embedder)
    token = "x" * 40
    app = build_http_app(index, token=token, embedder=embedder, allowed_hosts=["testserver"])
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "read_hybrid_source", "arguments": {"source_id": "src-1", "locator": "page 2", "limit": 1}}}
    headers = {"Accept": "application/json, text/event-stream", "Authorization": "Bearer " + token}
    with TestClient(app) as client:
        first_result = client.post("/mcp", json=body, headers=headers).json()["result"]
        assert not first_result.get("isError"), first_result
        first = first_result.get("structuredContent") or json.loads(first_result["content"][0]["text"])
        first_chunk = first["chunks"][0]
        assert first_chunk["text"] == text[:3000]
        assert first_chunk["next_char_offset"] == 3000
        body["params"]["arguments"]["char_offset"] = first_chunk["next_char_offset"]
        continued_result = client.post("/mcp", json=body, headers=headers).json()["result"]
        assert not continued_result.get("isError"), continued_result
        continued = continued_result.get("structuredContent") or json.loads(continued_result["content"][0]["text"])
        assert continued["chunks"][0]["text"] == text[3000:]
        assert continued["chunks"][0]["next_char_offset"] is None
