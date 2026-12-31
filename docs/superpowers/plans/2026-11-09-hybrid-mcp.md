# Independent Hybrid MCP Implementation Plan

> **For agentic workers:** use subagent-driven-development for independent modules; keep the existing MCP unchanged. Steps use checkbox syntax.

**Goal:** Deliver an independent working full-text plus semantic vector MCP with a complete copied evidence corpus and product-card vector index.

**Architecture:** Read-only evidence snapshot + compact product SQLite FTS5 + real local multilingual embeddings + cosine/RRF fusion. Separate HTTP/stdio entrypoints and immutable/versioned runtime artifacts.

**Tech Stack:** Python 3.11+, SQLite FTS5, NumPy, ONNX Runtime/tokenizers or FastEmbed, MCP SDK.

**Spec:** `docs/superpowers/specs/2026-11-09-hybrid-mcp.md`.

## Global constraints

- Old MCP files, database, cards, registration and processes remain unchanged.
- No original document writes or uploads. All generated content lives under this project's ignored data directory.
- Offline embedding build; no model downloads in requests. Exact variants, citations, SHA256 and extraction limitations survive retrieval.
- Use the exact interfaces/schema in the spec; report any necessary changes before integrating them.

## Task 1: Snapshot and lexical index

- [x] Write small real SQLite/card fixtures and tests: a valid card is indexed with its locator, while a stale hash and an unregistered source fail without publishing output; source file hashes stay unchanged.
- [x] Run `python -m pytest tests/test_index.py -q` and confirm the feature is absent.
- [x] Implement `index.py`/`text.py` from the spec; use SQLite backup with read-only input, a fresh staging directory, provenance checks, precomputed statistics and atomic publication. Never use writable connections on input.
- [x] Run the same tests, then create the actual evidence snapshot and confirm 2,404 imported cards and exact source/chunk counts.

## Task 2: Real local embeddings and vector build

- [x] Inspect available multilingual ONNX model artifacts; choose a small actual semantic model with reproducible identity and a complete offline model directory.
- [x] Add tests that reject nonfinite/wrong dimensions and incompatible vector metadata. Watch tests fail before implementation.
- [x] Implement the `LocalEmbedder` and `build_vectors` interfaces. Save float32 normalized vectors, ordered IDs and manifest hashes bound to snapshot/model identity.
- [x] Run tests and a real semantic smoke query; no hashing-only or synthetic embeddings are acceptable for delivered runtime.

## Task 3: Hybrid retrieval

- [x] Write behavior tests for lexical-only evidence, semantic-only match with a controlled boundary embedder, RRF merge, filters before truncation, 671A versus 671B isolation, bounded relative citations, source reading and index mismatch failures.
- [x] Run `python -m pytest tests/test_retrieval.py -q` before implementation.
- [x] Implement `HybridKnowledge` with read-only connections, one-time product/vector/model loads, compact responses and registered-source reads.
- [x] Run retrieval tests, then actual model queries and per-stage benchmarks against the real snapshot.

## Task 4: MCP and portable deployment

- [x] Write real stdio and HTTP auth tests using the schema/interfaces in the spec; confirm missing feature failures.
- [x] Implement independent server and CLI, authenticated stateless HTTP and bounded tool arguments; stdout remains protocol-clean.
- [x] Add launch scripts, isolated Compose/Docker templates, pinned dependency lock and Chinese README with vector scope and rebuild instructions.
- [x] Run all tests, real stdio with the actual snapshot/model, HTTP calls, model offline smoke and portable package verification. Record evidence in ignored reports.

## Final review

- [x] Review exact provenance and source read boundaries; test malformed inputs and mismatch failures.
- [x] Verify old code/config/database/cards checksums still match the baseline.
- [x] Commit only new source/tests/docs/templates on `codex/hybrid-retrieval`; never commit data/models/logs.
- [x] Deliver new project/portable package paths and startup details, with remote deployment status stated precisely.
