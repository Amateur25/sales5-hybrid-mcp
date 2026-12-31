"""Validate and copy an explicit allowlist into a new portable runtime folder."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
INDEX_FILES = ("manifest.json", "evidence.sqlite", "catalog.sqlite", "vectors.npy",
               "vector_ids.json", "vectors.json")
MODEL_FILES = ("model.json", "tokenizer.json", "onnx/model_quantized.onnx")
TOP_FILES = ("README.md", "AGENTS.md", "pyproject.toml", "requirements.txt", "requirements.lock.txt")


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(output, index, model_dir):
    output, index, model_dir = Path(output).resolve(), Path(index).resolve(), Path(model_dir).resolve()
    if output.exists():
        raise ValueError("Output already exists; choose a new directory")
    if output == PROJECT or PROJECT.is_relative_to(output):
        raise ValueError("Output must not contain the project")
    if output.is_relative_to(index) or output.is_relative_to(model_dir):
        raise ValueError("Output must not be inside runtime input directories")
    sys.path.insert(0, str(PROJECT))
    from sales5_hybrid.embeddings import LocalEmbedder
    from sales5_hybrid.retrieval import HybridKnowledge

    embedder = LocalEmbedder(model_dir)
    knowledge = HybridKnowledge(index, embedder=embedder)
    coverage = knowledge.coverage()
    if not coverage.get("ok"):
        raise ValueError("Snapshot coverage verification failed")
    files = [(PROJECT / name, Path(name)) for name in TOP_FILES]
    for folder, pattern in (("sales5_hybrid", "*.py"), ("docs", "*.md"),
                            ("scripts", "*.py"), ("scripts", "*.ps1"),
                            ("deploy", "Dockerfile"), ("deploy", "Dockerfile.dockerignore"),
                            ("deploy", "*.yaml")):
        files.extend((path, path.relative_to(PROJECT)) for path in (PROJECT / folder).rglob(pattern))
    files += [(index / name, Path("data/current") / name) for name in INDEX_FILES]
    files += [(model_dir / name, Path("data/models/e5-small") / name) for name in MODEL_FILES]
    for source_name, output_name in (
            ("model-license-provenance.json", "model-license-provenance.json"),
            ("pinned-model-readme.md", "model-license-upstream-readme.md")):
        source = PROJECT / "data/reports" / source_name
        if source.is_file():
            files.append((source, Path("docs") / output_name))
    for source, _ in files:
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Missing or symlinked bundle input: {source.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".hybrid-bundle-", dir=output.parent))
    try:
        hashes = {}
        for source, relative in sorted(files, key=lambda pair: pair[1].as_posix()):
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            before = _hash(source)
            shutil.copyfile(source, destination)
            if _hash(destination) != before or _hash(source) != before:
                raise ValueError(f"Bundle input changed while copying: {relative.as_posix()}")
            hashes[relative.as_posix()] = before
        # Validate the copied generation too, before making it visible as a bundle.
        HybridKnowledge(staging / "data/current", embedder=LocalEmbedder(staging / "data/models/e5-small"))
        result = {"format": 1, "snapshot_id": coverage["snapshot_id"],
                  "vector_scope": "product_cards", "files": hashes,
                  "excluded": ["original documents", "virtual environments", "logs", "secrets", "tests"],
                  "remote_deployment": "not performed"}
        (staging / "bundle-manifest.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.rename(output)
        return {"ok": True, "output": str(output), "file_count": len(hashes),
                "snapshot_id": coverage["snapshot_id"]}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--index", default=str(PROJECT / "data/current"))
    parser.add_argument("--model-dir", default=str(PROJECT / "data/models/e5-small"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(package(args.output, args.index, args.model_dir), ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"package-runtime: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
