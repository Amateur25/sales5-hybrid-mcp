import copy
import hashlib
import importlib
import json
import sqlite3
from pathlib import Path

import pytest


def build_snapshot(*args):
    return importlib.import_module("sales5_hybrid.index").build_snapshot(*args)


@pytest.fixture
def publication(tmp_path):
    db = tmp_path / "input.sqlite"
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE sources(id TEXT PRIMARY KEY, relative_path TEXT UNIQUE,
                source_path TEXT, category TEXT, brand TEXT, status TEXT,
                sha256 TEXT, active INTEGER, error TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, source_id TEXT,
                ordinal INTEGER, locator TEXT, text TEXT);
        """)
        con.execute("INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?)", (
            "src-1", "brand/manual.pdf", "Z:/unavailable/original.pdf",
            "波长计", "Bristol", "partial", "a" * 64, 1, "OCR pending"))
        con.execute("INSERT INTO chunks VALUES(1,'src-1',0,'page 2','671A wavelength accuracy')")
    evidence = {"relative_path": "brand/manual.pdf", "page": 2,
                "source_sha256": "a" * 64, "quote": "671A wavelength accuracy",
                "original_quote_verification": {"source_sha256": "a" * 64,
                    "method": "original_pdf_text", "quote_identity_sha256": "b" * 64}}
    card = {"id": "bristol-671a", "brand": "Bristol", "category": "波长计",
            "name": "671A Laser Wavelength Meter", "models": ["671A"],
            "summary_zh": "用于连续激光的波长测量", "record_kind": "model",
            "evidence": [evidence], "identity_evidence": [copy.deepcopy(evidence)],
            "applications": [{"task_zh": "连续激光测量", "evidence": [copy.deepcopy(evidence)]}],
            "specifications": [{"name": "准确度", "value": "0.2", "unit": "ppm",
                "conditions": "1000 nm", "evidence": [copy.deepcopy(evidence)]}],
            "limitations": "OCR pending; preserve unknowns"}
    cards = tmp_path / "products.json"
    cards.write_text(json.dumps([card], ensure_ascii=False), encoding="utf-8")
    return db, cards, tmp_path / "snapshot", card


def rewrite(cards, value):
    cards.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def test_snapshot_preserves_sources_payload_and_deduplicates_nested_refs(publication):
    db, cards, out, card = publication
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (db, cards)]
    manifest = build_snapshot(str(db), cards, out)
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in (db, cards)] == before
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8")) == manifest
    with sqlite3.connect(out / "catalog.sqlite") as con:
        payload, models, search_text = con.execute("SELECT payload,models,search_text FROM cards").fetchone()
        assert json.loads(payload) == card
        assert json.loads(models) == ["671A"]
        assert "准确度" in search_text and "0.2" in search_text and "1000 nm" in search_text
        assert con.execute("SELECT * FROM refs").fetchall() == [(
            card["id"], "src-1", "brand/manual.pdf", "page 2", "a" * 64, "671A wavelength accuracy")]
        meta = dict(con.execute("SELECT key,value FROM meta"))
        assert meta["snapshot_id"] == manifest["snapshot_id"]
        coverage = json.loads(meta["coverage"])
        assert coverage["files"] == coverage["indexed_chunks"] == coverage["imported_cards"] == 1
        assert coverage["statuses"] == {"partial": 1}
        assert coverage["vector_scope"] == "product_cards"
        assert coverage["model_count"] == 1 and coverage["family_count"] == 0
    with sqlite3.connect(out / "evidence.sqlite") as con:
        assert con.execute("SELECT source_path,status FROM sources").fetchone() == (
            "Z:/unavailable/original.pdf", "partial")


@pytest.mark.parametrize("change", ["stale", "unknown", "wrong_id", "unverified", "bad_verification", "no_locator", "traversal"])
def test_invalid_nested_citations_do_not_publish(publication, change):
    db, cards, out, card = publication
    ref = card["applications"][0]["evidence"][0]
    if change == "stale": ref["source_sha256"] = "c" * 64
    elif change == "unknown": ref["relative_path"] = "missing.pdf"
    elif change == "wrong_id": ref["source_id"] = "wrong-id"
    elif change == "unverified": ref.pop("original_quote_verification")
    elif change == "bad_verification": ref["original_quote_verification"]["source_sha256"] = "d" * 64
    elif change == "no_locator": ref.pop("page")
    elif change == "traversal": ref["relative_path"] = "../brand/manual.pdf"
    rewrite(cards, [card])
    with pytest.raises(ValueError): build_snapshot(db, cards, out)
    assert not out.exists()
    assert not list(out.parent.glob(".snapshot-*.tmp"))


@pytest.mark.parametrize("change", ["duplicate", "empty", "bad_models", "bad_id", "bad_evidence", "bad_kind"])
def test_malformed_publication_rejected(publication, change):
    db, cards, out, card = publication
    values = [card]
    if change == "duplicate": values.append(copy.deepcopy(card))
    elif change == "empty": values = []
    elif change == "bad_models": card["models"] = "671A"
    elif change == "bad_id": card["id"] = ""
    elif change == "bad_evidence": card["evidence"] = "not evidence"
    elif change == "bad_kind": card["record_kind"] = "guessed"
    rewrite(cards, values)
    with pytest.raises(ValueError): build_snapshot(db, cards, out)
    assert not out.exists()


def test_refuses_existing_output(publication):
    db, cards, out, _ = publication
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError): build_snapshot(db, cards, out)
    assert sentinel.read_text() == "keep"


def test_tokens_enable_chinese_model_matching_and_safe_fts(publication):
    text = importlib.import_module("sales5_hybrid.text")
    terms = text.tokens("测量波长 ＸＹ-６７１Ａ")
    assert {"测", "测量", "波长", "xy-671a", "671a"} <= set(terms)
    assert text.fts_query(" \x00 ** () ") is None
    assert len(text.tokens("波长 " * 100000)) <= 4096
    db, cards, out, _ = publication
    build_snapshot(db, cards, out)
    with sqlite3.connect(out / "catalog.sqlite") as con:
        for query in ["671A", "连续激光", '671A" OR (NOT NEAR*)', "准确度 0.2 ppm"]:
            rows = con.execute("SELECT card_id FROM card_fts WHERE card_fts MATCH ?", (text.fts_query(query),)).fetchall()
            assert rows == [("bristol-671a",)]


def test_non_evidence_prose_is_excluded_from_embedding_text(publication):
    db, cards, out, card = publication
    card["evidence"][0]["quote"] = "EVIDENCE_ONLY_SECRET " * 5000
    card["summary_zh"] += "词" * 30000
    rewrite(cards, [card])
    build_snapshot(db, cards, out)
    with sqlite3.connect(out / "catalog.sqlite") as con:
        value = con.execute("SELECT search_text FROM cards").fetchone()[0]
        assert len(value) <= 16000
        assert "EVIDENCE_ONLY_SECRET" not in value


def test_snapshot_includes_committed_wal_records(publication):
    db, cards, out, _ = publication
    # A filesystem copy of only the main DB would silently omit this row.
    with sqlite3.connect(db) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("INSERT INTO chunks VALUES(2,'src-1',1,'page 3','committed WAL evidence')")
        writer.commit()
        build_snapshot(db, cards, out)
        with sqlite3.connect(out / "evidence.sqlite") as copied:
            assert copied.execute("SELECT text FROM chunks WHERE id=2").fetchone() == ("committed WAL evidence",)


@pytest.mark.parametrize("change", ["integer_verification_sha", "bad_aliases", "bad_keywords", "bad_task", "bad_field_evidence"])
def test_malformed_nested_publication_raises_value_error(publication, change):
    db, cards, out, card = publication
    if change == "integer_verification_sha":
        card["evidence"][0]["original_quote_verification"]["source_sha256"] = 123
    elif change == "bad_aliases": card["aliases"] = "not-an-array"
    elif change == "bad_keywords": card["applications"][0]["keywords"] = "not-an-array"
    elif change == "bad_task": card["applications"][0]["task_zh"] = {"guess": True}
    elif change == "bad_field_evidence": card["field_evidence"] = {"brand": "not-an-array"}
    rewrite(cards, [card])
    with pytest.raises(ValueError): build_snapshot(db, cards, out)
    assert not out.exists()


def test_duplicate_json_fields_rejected(publication):
    db, cards, out, _ = publication
    original = cards.read_text(encoding="utf-8")
    cards.write_text(original.replace('"id":', '"id":"conflicting-id","id":', 1), encoding="utf-8")
    with pytest.raises(ValueError): build_snapshot(db, cards, out)
    assert not out.exists()
