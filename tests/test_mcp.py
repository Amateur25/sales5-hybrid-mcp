import asyncio
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_cli_help_has_offline_build_and_separate_server_commands():
    proc = subprocess.run([sys.executable, "-m", "sales5_hybrid", "--help"],
                          capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    for command in ("snapshot", "prepare-model", "embed", "serve", "verify", "benchmark"):
        assert command in proc.stdout


def test_package_refuses_existing_output_without_touching_its_contents(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    proc = subprocess.run([sys.executable, "scripts/package_runtime.py", "--output", str(output)],
                          capture_output=True, text=True, timeout=15)
    assert proc.returncode == 2
    assert "already exists" in proc.stderr
    assert sentinel.read_text(encoding="utf-8") == "unchanged"


def test_real_stdio_initializes_and_reads_registered_evidence():
    index = os.environ.get("SALES5_HYBRID_TEST_INDEX")
    if not index:
        pytest.skip("Set SALES5_HYBRID_TEST_INDEX for actual offline-model stdio integration")

    async def run():
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        args = ["-m", "sales5_hybrid", "serve", "--index", index]
        model = os.environ.get("SALES5_HYBRID_MODEL_DIR")
        if model:
            args += ["--model-dir", model]
        params = StdioServerParameters(command=sys.executable, args=args, env=dict(os.environ))
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "get_hybrid_coverage", "search_hybrid_products", "search_hybrid_applications",
                    "get_hybrid_product", "search_hybrid_sources", "read_hybrid_source"}
                result = await session.call_tool("get_hybrid_coverage", {})
                assert not result.isError
                payload = result.structuredContent or json.loads(result.content[0].text)
                assert payload["ok"] is True
                search = await session.call_tool("search_hybrid_products", {"query": "671A", "limit": 1})
                assert not search.isError
                found = search.structuredContent or json.loads(search.content[0].text)
                assert found["mode"] == "hybrid" and found["products"]
                citation = found["products"][0]["citations"][0]
                evidence = await session.call_tool("read_hybrid_source", {
                    "source_id": citation["source_id"], "locator": citation["locator"], "limit": 1})
                assert not evidence.isError
                original = evidence.structuredContent or json.loads(evidence.content[0].text)
                assert original["ok"] is True and original["chunks"]
                invalid = await session.call_tool("read_hybrid_source", {"source_id": "../secret"})
                if not invalid.isError:
                    rejected = invalid.structuredContent or json.loads(invalid.content[0].text)
                    assert rejected["ok"] is False and "chunks" not in rejected
                empty = await session.call_tool("search_hybrid_products", {"query": "  "})
                assert empty.isError or (empty.structuredContent or {}).get("ok") is False
    asyncio.run(run())
