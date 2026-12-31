"""Offline builders and independent MCP service entrypoint."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _parser():
    parser = argparse.ArgumentParser(prog="sales5-hybrid")
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("snapshot", help="Copy read-only evidence and validate published cards")
    snapshot.add_argument("--source-db", required=True)
    snapshot.add_argument("--cards", required=True)
    snapshot.add_argument("--output", required=True)
    prepare = commands.add_parser("prepare-model", help="Explicitly download and pin the multilingual model")
    prepare.add_argument("--model-dir", default=os.environ.get("SALES5_HYBRID_MODEL_DIR"))
    for name, help_text in (("embed", "Build immutable card vectors offline"),
                            ("serve", "Run the independent read-only MCP"),
                            ("verify", "Verify snapshot/model/vector integrity"),
                            ("benchmark", "Time startup and a local retrieval query")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--index", default=os.environ.get("SALES5_HYBRID_INDEX"),
                             required=not bool(os.environ.get("SALES5_HYBRID_INDEX")))
        command.add_argument("--model-dir", default=os.environ.get("SALES5_HYBRID_MODEL_DIR"))
        if name == "serve":
            command.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
            command.add_argument("--host", default=os.environ.get("SALES5_HYBRID_HOST", "127.0.0.1"))
            command.add_argument("--port", type=int, default=int(os.environ.get("SALES5_HYBRID_PORT", "8001")))
        if name == "benchmark":
            command.add_argument("--query", default="激光波长测量")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "snapshot":
            from .index import build_snapshot
            result = build_snapshot(args.source_db, args.cards, args.output)
        elif args.command == "prepare-model":
            from .embeddings import prepare_model
            result = prepare_model(args.model_dir)
        else:
            embedder = None
            if args.model_dir:
                from .embeddings import LocalEmbedder
                embedder = LocalEmbedder(args.model_dir)
            if args.command == "embed":
                from .embeddings import LocalEmbedder
                from .vectors import build_vectors
                result = build_vectors(args.index, embedder or LocalEmbedder())
            elif args.command == "serve":
                from .server import build_http_app, build_server
                if args.transport == "stdio":
                    build_server(args.index, embedder=embedder).run(transport="stdio")
                else:
                    if not 1 <= args.port <= 65535:
                        raise ValueError("port must be between 1 and 65535")
                    import uvicorn
                    allowed_hosts = _env_list("SALES5_HYBRID_ALLOWED_HOSTS")
                    allowed_origins = _env_list("SALES5_HYBRID_ALLOWED_ORIGINS")
                    app = build_http_app(args.index, embedder=embedder,
                                         allowed_hosts=allowed_hosts, allowed_origins=allowed_origins)
                    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
                return 0
            else:
                from .retrieval import HybridKnowledge
                started = time.perf_counter()
                knowledge = HybridKnowledge(args.index, embedder=embedder)
                startup = time.perf_counter() - started
                result = knowledge.coverage()
                if args.command == "benchmark":
                    started = time.perf_counter()
                    search = knowledge.search(args.query)
                    result = {"ok": search.get("ok", False), "startup_seconds": startup,
                              "search_seconds": time.perf_counter() - started, "search": search,
                              "scope": "local process; not remote-server performance"}
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"sales5-hybrid: {exc}", file=sys.stderr)
        return 2


def _env_list(name):
    value = os.environ.get(name)
    return [part.strip() for part in value.split(",") if part.strip()] if value else None


if __name__ == "__main__":
    raise SystemExit(main())
