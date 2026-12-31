"""Immutable evidence retrieval with independently ranked lexical/dense legs."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
import unicodedata

import numpy as np

from .text import fts_query, tokens
from .vectors import load_vectors


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _read_db(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()


def _quantity_free(query):
    normalized = unicodedata.normalize("NFKC", query).casefold()
    # A wavelength/power/frequency in a request is a requirement, not a model.
    # Strip quantities before extracting tokens, including their numeric parts.
    quantity = re.compile(r"(?<![a-z0-9])\d+(?:[.,]\d+)?"
        r"(?:\s*(?:[-–—~至到]|to)\s*\d+(?:[.,]\d+)?)?(?:\s*[-–]?\s*"
        r"(?:thz|ghz|mhz|khz|hz|nm|[μµu]m|mm|cm|pm|kw|mw|uw|[μµ]w|"
        r"ms|us|ns|ps|fs|dbm|db|kv|mv|uv|ma|ua|ppm|ppb|fps|bits?|kelvin|°c|"
        r"纳米|微米|毫米|厘米|皮米|千瓦|毫瓦|微瓦|瓦特|太赫兹|吉赫兹|兆赫兹|千赫兹|赫兹|"
        r"纳秒|皮秒|飞秒|微秒|毫秒|毫伏|千伏|毫安|微安|摄氏度)"
        r"|\s+(?:w|v|a|k))(?![a-z0-9])")
    return quantity.sub(" ", normalized)


def _required_models(query):
    terms = tokens(_quantity_free(query))
    units = re.compile(r"^\d+(?:[._]\d+)?(?:nm|um|mm|cm|pm|hz|khz|mhz|ghz|thz|mw|kw|w|ms|us|ns|ps|fs|db|dbm|v|mv|kv|ma|ua|ppm|ppb|fps|bit|bits|k|c)$")
    return [term for term in terms if term.isascii() and not units.fullmatch(term)
            and ((any(c.isdigit() for c in term) and any(c.isalpha() for c in term))
                 or (term.isdigit() and len(term) >= 3 and not 1900 <= int(term) <= 2099))]


def _compact_text(value, limit):
    value = str(value or "")
    return value[:limit]


class HybridKnowledge:
    """Load/check once per process; hot tools never hash or copy entire corpus."""

    def __init__(self, index_dir, embedder=None):
        self.root = Path(index_dir).resolve()
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported snapshot schema version")
        self.snapshot_id = manifest["snapshot_id"]
        for name in ("catalog.sqlite", "evidence.sqlite"):
            expected = manifest.get("files", {}).get(name)
            if not expected or _sha256(self.root / name) != expected:
                raise ValueError(f"Snapshot hash mismatch: {name}")
        with _read_db(self.root / "catalog.sqlite") as db:
            meta = dict(db.execute("SELECT key,value FROM meta"))
            if meta.get("snapshot_id") != self.snapshot_id:
                raise ValueError("Catalog snapshot identity mismatch")
            self._coverage = json.loads(meta["coverage"])
            self.cards = {row["id"]: dict(row) for row in db.execute(
                "SELECT id,brand,category,name,models,summary FROM cards ORDER BY id")}
        for card in self.cards.values():
            card["models"] = json.loads(card["models"])
            card["_model_terms"] = set(tokens(" ".join(card["models"]) + " " + card["name"]))
        full_models = {unicodedata.normalize("NFKC", model).casefold().strip()
                       for card in self.cards.values() for model in card["models"]}
        self._known_models = {model for model in full_models if " " not in model and len(model) >= 2}
        self._model_phrases = {model: re.compile(r"(?<![a-z0-9])" + re.escape(model) + r"(?![a-z0-9])")
                               for model in full_models if " " in model}
        if embedder is None:
            from .embeddings import LocalEmbedder
            embedder = LocalEmbedder()
        self.embedder = embedder
        self.vector_ids, self.vectors, self.vector_meta = load_vectors(
            self.root, self.snapshot_id, embedder.identity)
        if set(self.vector_ids) != set(self.cards):
            raise ValueError("Vector IDs do not match imported product cards")
        if self.vectors.shape[1] != embedder.dimension:
            raise ValueError("Model/vector dimension mismatch")
        self._vector_positions = {pid: i for i, pid in enumerate(self.vector_ids)}

    def coverage(self):
        return {"ok": True, **self._coverage, "snapshot_id": self.snapshot_id,
                "verified_product_records": len(self.cards), "vector_scope": "product_cards",
                "vector_records": len(self.vector_ids), "embedding_model": self.embedder.identity,
                "retrieval": "SQLite FTS5 + dense cosine + reciprocal rank fusion",
                "note": "Imported upstream publication; similarity does not verify applicability. Full source corpus is lexical; vectors cover product cards."}

    def _eligible(self, query, category, brand):
        normalized = _quantity_free(query)
        original = unicodedata.normalize("NFKC", query)

        def explicit_identifier(model):
            # COUNT/ATTENUATOR can also be ordinary English requirements.
            # Alphabetic identifiers require explicit acronym spelling.
            return any(c.isdigit() for c in model) or bool(re.search(
                r"(?<![A-Za-z0-9])" + re.escape(model.upper()) + r"(?![A-Za-z0-9])", original))

        models = {model for model in set(tokens(normalized)) & self._known_models if explicit_identifier(model)}
        phrases = [model for model, pattern in self._model_phrases.items()
                   if pattern.search(normalized) and explicit_identifier(model)]
        return {pid for pid, card in self.cards.items()
                if (not category or card["category"].casefold() == category.casefold())
                and (not brand or card["brand"].casefold() == brand.casefold())
                and all(model in card["_model_terms"] for model in models)
                and all(any(phrase == unicodedata.normalize("NFKC", model).casefold().strip()
                            for model in card["models"]) for phrase in phrases)}

    def _lexical(self, query, eligible, count):
        match = fts_query(query)
        if not match or not eligible:
            return []
        ids = sorted(eligible)
        marks = ",".join("?" for _ in ids)
        sql = ("SELECT card_id,bm25(card_fts) AS score FROM card_fts WHERE card_fts MATCH ? "
               f"AND card_id IN ({marks}) ORDER BY score,card_id LIMIT ?")
        with _read_db(self.root / "catalog.sqlite") as db:
            return [row[0] for row in db.execute(sql, [match, *ids, count])]

    def _dense(self, query, eligible, count):
        if not eligible:
            return []
        vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        if vector.shape != (self.embedder.dimension,) or not np.isfinite(vector).all():
            raise ValueError("Query embedding has invalid shape or nonfinite values")
        norm = float(np.linalg.norm(vector))
        if norm <= 0:
            raise ValueError("Query embedding has zero norm")
        vector = vector / norm
        ids = sorted(eligible)
        positions = np.asarray([self._vector_positions[pid] for pid in ids])
        scores = self.vectors[positions] @ vector
        order = np.argsort(-scores, kind="stable")[:count]
        return [ids[int(i)] for i in order]

    def _citations(self, pid, limit=4):
        with _read_db(self.root / "catalog.sqlite") as db:
            rows = db.execute("SELECT DISTINCT source_id,relative_path,locator,source_sha256 "
                              "FROM refs WHERE card_id=? LIMIT ?", (pid, limit))
            return [dict(row) for row in rows]

    def search(self, query, category=None, brand=None, limit=5, mode="hybrid"):
        if mode not in {"hybrid", "lexical", "vector"}:
            raise ValueError("mode must be hybrid, lexical or vector")
        if not isinstance(query, str):
            raise ValueError("query must be text")
        query = query.strip()[:2048]
        limit = max(1, min(int(limit), 10))
        if not query:
            return {"ok": True, "query": query, "mode": mode, "products": [], "timing_ms": {}}
        start = time.perf_counter()
        eligible = self._eligible(query, category, brand)
        candidates = min(max(limit * 8, 40), 100)
        lexical = self._lexical(query, eligible, candidates) if mode != "vector" else []
        lexical_done = time.perf_counter()
        dense = self._dense(query, eligible, candidates) if mode != "lexical" else []
        dense_done = time.perf_counter()
        ranks = {}
        for leg, ids in (("lexical_rank", lexical), ("vector_rank", dense)):
            for rank, pid in enumerate(ids, 1):
                entry = ranks.setdefault(pid, {"rrf_score": 0.0})
                entry[leg] = rank
                entry["rrf_score"] += 1 / (60 + rank)
        ordered = sorted(ranks, key=lambda pid: (-ranks[pid]["rrf_score"], pid))[:limit]
        products = []
        for pid in ordered:
            card = self.cards[pid]
            products.append({key: card[key] for key in ("id", "brand", "category", "name", "models")}
                            | {"summary_zh": card["summary"][:700], "citations": self._citations(pid),
                               "retrieval": ranks[pid]})
        return {"ok": True, "query": query, "mode": mode, "products": products,
                "vector_scope": "product_cards", "snapshot_id": self.snapshot_id,
                "timing_ms": {"lexical": round((lexical_done - start) * 1000, 3),
                              "vector": round((dense_done - lexical_done) * 1000, 3),
                              "total": round((time.perf_counter() - start) * 1000, 3)},
                "note": "Semantic similarity is a retrieval aid; verify source evidence, variants, units and conditions before recommendation."}

    def product(self, product_id):
        if product_id not in self.cards:
            return {"ok": False, "error": "Unknown product ID; search first."}
        with _read_db(self.root / "catalog.sqlite") as db:
            payload = json.loads(db.execute("SELECT payload FROM cards WHERE id=?", (product_id,)).fetchone()[0])
            registered_refs = [dict(row) for row in db.execute(
                "SELECT source_id,relative_path,locator,source_sha256 FROM refs WHERE card_id=?", (product_id,))]
        source_ids = {ref["relative_path"]: ref["source_id"] for ref in registered_refs}

        def field_evidence(refs):
            result = []
            for ref in refs[:3]:
                relative = ref.get("relative_path")
                if relative not in source_ids:
                    continue
                quote = str(ref.get("quote", ""))
                result.append({"source_id": source_ids[relative], "relative_path": relative,
                    "locator": ref.get("locator") or f"page {ref.get('page')}",
                    "source_sha256": ref.get("source_sha256"), "quote": quote[:1000],
                    "quote_truncated": len(quote) > 1000,
                    "original_quote_verification": ref.get("original_quote_verification")})
            return result
        result = {key: payload.get(key) for key in
                  ("id", "brand", "category", "name", "models", "record_kind", "aliases")}
        result["summary_zh"] = _compact_text(payload.get("summary_zh"), 2000)
        limitations = payload.get("limitations")
        unknown_limitations = limitations is None
        limitations = limitations or []
        if isinstance(limitations, str):
            limitations = [limitations]
        result["limitations"] = None if unknown_limitations else [_compact_text(item, 1000) for item in limitations[:20]]
        specs = payload.get("specifications", [])
        result["specifications"] = [{key: _compact_text(item[key], 1800) for key in
            ("name", "value", "unit", "conditions", "date") if key in item}
            | {"evidence": field_evidence(item.get("evidence", []))} for item in specs[:60]]
        applications = payload.get("applications", [])
        result["applications"] = [{"task_zh": _compact_text(item.get("task_zh"), 1000),
                                   "keywords": [_compact_text(x, 100) for x in item.get("keywords", [])[:20]],
                                   "evidence": field_evidence(item.get("evidence", []))}
                                  for item in applications[:15]]
        with _read_db(self.root / "catalog.sqlite") as db:
            refs = [dict(row) for row in db.execute("SELECT source_id,relative_path,locator,source_sha256,quote "
                                                  "FROM refs WHERE card_id=? LIMIT 26", (product_id,))]
        result["evidence"] = [{**row, "quote": row["quote"][:1200], "quote_truncated": len(row["quote"]) > 1200}
                              for row in refs[:25]]
        result["truncated"] = len(specs) > 60 or len(applications) > 15 or len(refs) > 25 or len(limitations) > 20
        result["citations"] = self._citations(product_id, 10)
        return {"ok": True, "product": result, "snapshot_id": self.snapshot_id,
                "provenance": "imported_upstream_publication", "note": "Evidence verification is inherited from the upstream publication; not newly certified by vector retrieval."}

    def search_sources(self, query, category=None, brand=None, limit=5):
        if not isinstance(query, str):
            raise ValueError("query must be text")
        match = fts_query(query)
        if not match:
            return {"ok": True, "evidence": []}
        models = _required_models(query)
        if models:
            match = "(" + match + ") AND " + " AND ".join('"' + m.replace('"', '""') + '"' for m in models)
        where, args = ["chunk_fts MATCH ?", "s.active=1"], [match]
        for field, value in (("category", category), ("brand", brand)):
            if value:
                where.append(f"s.{field}=? COLLATE NOCASE")
                args.append(value)
        sql = ("SELECT c.source_id,c.locator,substr(c.text,1,1600) excerpt,length(c.text) text_length,"
               "s.relative_path,s.sha256 source_sha256,s.status,s.brand,s.category,s.document_type,"
               "bm25(chunk_fts) score FROM chunk_fts JOIN chunks c ON c.id=chunk_fts.chunk_id "
               "JOIN sources s ON s.id=c.source_id WHERE " + " AND ".join(where)
               + " ORDER BY score LIMIT ?")
        with _read_db(self.root / "evidence.sqlite") as db:
            evidence = [dict(row) for row in db.execute(sql, [*args, max(1, min(int(limit), 10))])]
        for row in evidence:
            row["truncated"] = row.pop("text_length") > 1600
            row["citation"] = f"{row['relative_path']} [{row['locator']}]"
        return {"ok": True, "query": query[:2048], "evidence": evidence, "mode": "lexical",
                "snapshot_id": self.snapshot_id,
                "note": "Original extraction status retained; OCR and partial evidence require source-page review."}

    def read_source(self, source_id, locator=None, offset=0, limit=3, char_offset=0):
        offset, limit = max(0, min(int(offset), 10000000)), max(1, min(int(limit), 5))
        char_offset = max(0, min(int(char_offset), 10000000))
        with _read_db(self.root / "evidence.sqlite") as db:
            source = db.execute("SELECT id,relative_path,category,brand,document_type,status,sha256 "
                                "FROM sources WHERE id=? AND active=1", (source_id,)).fetchone()
            if not source:
                return {"ok": False, "error": "Unknown or inactive registered source", "source_id": source_id}
            source = dict(source)
            if "error" in {row[1] for row in db.execute("PRAGMA table_info(sources)")}:
                error = db.execute("SELECT error FROM sources WHERE id=?", (source_id,)).fetchone()[0]
                source["error"] = error[:2000] if error else error
            where, args = "source_id=?", [source_id]
            if locator:
                escaped = locator.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                where += " AND (locator=? OR locator LIKE ? ESCAPE '\\' OR locator LIKE ? ESCAPE '\\')"
                args += [locator, escaped + ", part %", escaped + ", OCR (%"]
            sql = "SELECT ordinal,locator,substr(text,?,3000) text,length(text) text_length FROM chunks WHERE "
            rows = [dict(row) for row in db.execute(sql + where + " ORDER BY ordinal LIMIT ? OFFSET ?", [char_offset + 1, *args, limit + 1, offset])]
        chunks = rows[:limit]
        for row in chunks:
            row["original_characters"] = row.pop("text_length")
            row["char_offset"] = char_offset
            row["truncated"] = row["original_characters"] > char_offset + len(row["text"])
            row["next_char_offset"] = char_offset + len(row["text"]) if row["truncated"] else None
        return {"ok": True, "source": source, "chunks": chunks, "offset": offset,
                "next_offset": offset + limit if len(rows) > limit else None,
                "note": "Continue long blocks with the same source_id, locator and block offset, limit=1, and next_char_offset as char_offset. Extraction errors and OCR status are retained."}
