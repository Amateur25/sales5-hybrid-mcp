"""Behavior tests: retrieve real indexed fixtures, double only the ML boundary."""
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from sales5_hybrid.retrieval import HybridKnowledge
from sales5_hybrid.vectors import build_vectors


class BoundaryEmbedder:
    identity = "test-semantic-boundary-v1"
    dimension = 3

    def embed_documents(self, texts):
        return np.asarray([[0, 1, 0] if "HCAM" in text else [1, 0, 0]
                           for text in texts], dtype=np.float32)

    def embed_query(self, text):
        return np.asarray([0, 1, 0] if "weak" in text or "671A" in text else [1, 0, 0],
                          dtype=np.float32)


@pytest.fixture
def fixture_index(tmp_path):
    index = tmp_path / "index"
    index.mkdir()
    with sqlite3.connect(index / "evidence.sqlite") as db:
        db.executescript("""
        CREATE TABLE sources(id TEXT PRIMARY KEY, relative_path TEXT, source_path TEXT,
          category TEXT, brand TEXT, document_type TEXT, status TEXT, sha256 TEXT, active INT, error TEXT);
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, source_id TEXT, ordinal INT, locator TEXT, text TEXT);
        CREATE INDEX chunk_source ON chunks(source_id, ordinal);
        CREATE VIRTUAL TABLE chunk_fts USING fts5(tokens, source_id UNINDEXED, chunk_id UNINDEXED);
        """)
        db.execute("INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?,?)", (
            "registered-meter", "Meters/spec.pdf", "C:/private/original.pdf", "Metrology",
            "Bristol", "datasheet", "partial", "a" * 64, 1, "OCR units require original-page review"))
        db.execute("INSERT INTO chunks VALUES(?,?,?,?,?)", (
            1, "registered-meter", 0, "page 2", "671A accuracy 0.2 ppm under stated conditions. " + "x" * 5000))
        db.execute("INSERT INTO chunk_fts VALUES(?,?,?)", (
            "671a accuracy 0.2 ppm stated conditions", "registered-meter", 1))
    with sqlite3.connect(index / "catalog.sqlite") as db:
        db.executescript("""
        CREATE TABLE cards(id TEXT PRIMARY KEY, brand TEXT, category TEXT, name TEXT,
          models TEXT, summary TEXT, search_text TEXT, payload TEXT);
        CREATE VIRTUAL TABLE card_fts USING fts5(tokens, card_id UNINDEXED);
        CREATE TABLE refs(card_id TEXT, source_id TEXT, relative_path TEXT, locator TEXT,
          source_sha256 TEXT, quote TEXT);
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        """)
        rows = [
            ("meter-a", "Bristol", "Metrology", "671A Wavelength Meter", ["671A"], "CW wavelength measurement"),
            ("meter-b", "Bristol", "Metrology", "671B Wavelength Meter", ["671B"], "CW wavelength measurement"),
            ("camera", "ShadeCam", "Imaging", "HCAM Single Photon Camera", ["HCAM", "COUNT", "ATTENUATOR"], "Sensitive imaging"),
        ]
        for pid, brand, category, name, models, summary in rows:
            payload = {"id": pid, "brand": brand, "category": category, "name": name,
                       "models": models, "summary_zh": summary, "record_kind": "model",
                       "specifications": [{"name": "accuracy", "value": "0.2", "unit": "ppm", "conditions": "stated conditions", "evidence": [{
                           "relative_path": "Meters/spec.pdf", "page": 2, "source_sha256": "a" * 64,
                           "quote": "accuracy 0.2 ppm", "original_quote_verification": {"method": "original_pdf_text"}}]}],
                       "applications": [{"task_zh": "CW measurement", "evidence": [{"quote": "z" * 20000}]}],
                       "limitations": ["Published document only"],
                       "evidence": [{"relative_path": "Meters/spec.pdf", "locator": "page 2", "source_sha256": "a" * 64}]}
            search_text = name + " " + summary
            db.execute("INSERT INTO cards VALUES(?,?,?,?,?,?,?,?)", (
                pid, brand, category, name, json.dumps(models), summary, search_text, json.dumps(payload)))
            db.execute("INSERT INTO card_fts VALUES(?,?)", (search_text.lower(), pid))
            db.execute("INSERT INTO refs VALUES(?,?,?,?,?,?)", (
                pid, "registered-meter", "Meters/spec.pdf", "page 2", "a" * 64, "accuracy 0.2 ppm"))
        db.execute("INSERT INTO meta VALUES('snapshot_id','fixture-v1')")
        db.execute("INSERT INTO meta VALUES('coverage',?)", (json.dumps({
            "files": 1, "indexed_chunks": 1, "imported_cards": 3,
            "model_count": 3, "family_count": 0, "vector_scope": "product_cards"}),))
    files = {name: hashlib.sha256((index / name).read_bytes()).hexdigest()
             for name in ("catalog.sqlite", "evidence.sqlite")}
    (index / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "snapshot_id": "fixture-v1", "files": files}), encoding="utf-8")
    build_vectors(index, BoundaryEmbedder())
    return index


def test_semantic_retrieval_succeeds_without_query_word_overlap(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    found = kb.search("detect weak light events", limit=1)
    assert found["ok"]
    assert found["mode"] == "hybrid"
    assert found["products"][0]["id"] == "camera"
    assert found["products"][0]["retrieval"]["vector_rank"] == 1
    assert not kb.search("detect weak light events", mode="lexical")["products"]


def test_model_variant_is_never_replaced_by_semantic_neighbor(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    products = kb.search("671A", limit=5)["products"]
    assert [p["id"] for p in products] == ["meter-a"]
    assert products[0]["citations"][0]["locator"] == "page 2"
    assert products[0]["citations"][0]["source_sha256"] == "a" * 64


def test_metadata_filter_applies_before_vector_truncation(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    found = kb.search("detect weak light events", brand="Bristol", limit=1)
    assert len(found["products"]) == 1
    assert found["products"][0]["brand"] == "Bristol"
    assert not kb.search("laser", category="Missing")["products"]


def test_summaries_do_not_copy_nested_evidence_or_large_card_bodies(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    found = kb.search("671A")
    assert len(json.dumps(found).encode()) < 15000
    assert "z" * 100 not in json.dumps(found)
    card = kb.product("meter-a")
    assert card["product"]["specifications"][0]["unit"] == "ppm"
    citation = card["product"]["specifications"][0]["evidence"][0]
    assert citation["source_id"] == "registered-meter"
    assert citation["locator"] == "page 2"
    assert citation["quote"] == "accuracy 0.2 ppm"
    assert citation["original_quote_verification"]["method"] == "original_pdf_text"
    assert "C:/private" not in json.dumps(card)


def test_source_search_and_registered_locator_read_are_bounded(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    found = kb.search_sources("671A")
    assert found["evidence"][0]["source_id"] == "registered-meter"
    assert found["evidence"][0]["relative_path"] == "Meters/spec.pdf"
    read = kb.read_source("registered-meter", locator="page 2")
    assert read["chunks"][0]["text"].startswith("671A accuracy")
    assert read["source"]["error"] == "OCR units require original-page review"
    assert read["chunks"][0]["truncated"] is True
    assert len(read["chunks"][0]["text"]) <= 3000
    assert "C:/private" not in json.dumps(read)
    assert kb.read_source("../../private.json")["ok"] is False


def test_truncated_source_blocks_can_be_read_to_the_end(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    first = kb.read_source("registered-meter", locator="page 2", limit=1)
    assert first["chunks"][0]["next_char_offset"] == 3000
    tail = kb.read_source("registered-meter", locator="page 2", limit=1, char_offset=3000)
    assert len(tail["chunks"][0]["text"]) > 1000
    assert tail["chunks"][0]["next_char_offset"] is None


def test_coverage_and_repeated_requests_do_not_mutate_snapshot(fixture_index):
    before = {p.name: p.read_bytes() for p in fixture_index.iterdir() if p.is_file()}
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    coverage = kb.coverage()
    assert coverage["vector_scope"] == "product_cards"
    assert coverage["vector_records"] == 3
    kb.search("wavelength")
    kb.search("wavelength")
    assert before == {p.name: p.read_bytes() for p in fixture_index.iterdir() if p.is_file()}


def test_missing_or_corrupt_index_is_refused(fixture_index):
    with (fixture_index / "catalog.sqlite").open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="hash|checksum|integrity"):
        HybridKnowledge(fixture_index, BoundaryEmbedder())


def test_bad_queries_and_limits_are_bounded(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    assert not kb.search("   ")["products"]
    with pytest.raises(ValueError):
        kb.search("laser", mode="invented")
    assert len(kb.search('" OR ** NEAR( laser )', limit=999)["products"]) <= 10


@pytest.mark.parametrize("query", ["532 nm laser", "1550-nm wavelength meter", "1.55 μm wavelength meter", "10 mW 671A", "400-700 nm laser", "400–700 nm laser", "1064纳米激光器", "500 毫瓦激光器", "CO2 laser"])
def test_physical_quantities_are_not_mistaken_for_exact_models(fixture_index, query):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    found = kb.search(query, mode="vector")
    assert found["products"]
    if "671A" in query:
        assert [p["id"] for p in found["products"]] == ["meter-a"]


def test_recognized_letter_model_is_an_exact_constraint(fixture_index):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    assert [p["id"] for p in kb.search("HCAM", mode="vector")["products"]] == ["camera"]


@pytest.mark.parametrize("query", ["photon count measurement", "optical attenuator"])
def test_generic_words_that_are_also_model_names_do_not_force_a_brand(fixture_index, query):
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    found = kb.search(query, brand="Bristol", mode="vector")
    assert found["products"]
    assert all(p["brand"] == "Bristol" for p in found["products"])


def test_product_keeps_missing_limitations_unknown_instead_of_crashing(fixture_index):
    with sqlite3.connect(fixture_index / "catalog.sqlite") as db:
        payload = json.loads(db.execute("SELECT payload FROM cards WHERE id='meter-a'").fetchone()[0])
        payload["limitations"] = None
        db.execute("UPDATE cards SET payload=? WHERE id='meter-a'", (json.dumps(payload),))
    manifest = json.loads((fixture_index / "manifest.json").read_text())
    manifest["files"]["catalog.sqlite"] = hashlib.sha256((fixture_index / "catalog.sqlite").read_bytes()).hexdigest()
    (fixture_index / "manifest.json").write_text(json.dumps(manifest))
    kb = HybridKnowledge(fixture_index, BoundaryEmbedder())
    assert kb.product("meter-a")["product"]["limitations"] is None
