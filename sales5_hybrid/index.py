"""Offline, atomic evidence snapshots and provenance-preserving card indices.

Original documents are never opened. Imported verification records describe
the upstream publication; validating their registered hashes does not repeat
or newly certify the upstream original-document review.
"""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import tempfile
from uuid import uuid4

from .text import tokens

_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_SCHEMA = """
CREATE TABLE cards(id TEXT PRIMARY KEY, brand TEXT, category TEXT, name TEXT,
    models TEXT, summary TEXT, search_text TEXT, payload TEXT);
CREATE VIRTUAL TABLE card_fts USING fts5(tokens, card_id UNINDEXED);
CREATE TABLE refs(card_id TEXT, source_id TEXT, relative_path TEXT,
    locator TEXT, source_sha256 TEXT, quote TEXT);
CREATE INDEX refs_card ON refs(card_id);
CREATE INDEX refs_source ON refs(source_id);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON value: {value}")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _readonly(path):
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON")
    return con


def _required_text(value, field):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"invalid {field}: a nonempty string is required")
    return value


def _relative_path(value):
    value = _required_text(value, "relative_path")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in value or str(path) != value:
        raise ValueError("citation must use an exact registered relative path")
    return value


def _validate_card(card, seen):
    if not isinstance(card, dict):
        raise ValueError("each published card must be an object")
    for field in ("id", "brand", "category", "name"):
        _required_text(card.get(field), field)
    if card["id"] in seen:
        raise ValueError(f"duplicate published card ID: {card['id']}")
    seen.add(card["id"])
    if card.get("record_kind") not in ("model", "family"):
        raise ValueError(f"invalid record_kind for {card['id']}")
    if card.get("verification_state") not in (None, "source_verified"):
        raise ValueError(f"unpublished verification_state for {card['id']}")
    models = card.get("models")
    if not isinstance(models, list) or any(not isinstance(x, str) or not x.strip() for x in models):
        raise ValueError(f"invalid models for {card['id']}")
    for field in ("evidence", "identity_evidence", "applications", "specifications"):
        if field in card and (not isinstance(card[field], list) or any(not isinstance(x, dict) for x in card[field])):
            raise ValueError(f"invalid {field} for {card['id']}")
    if "summary_zh" in card and not isinstance(card["summary_zh"], str):
        raise ValueError("invalid summary_zh")
    aliases = card.get("aliases", [])
    if not isinstance(aliases, list) or any(not isinstance(x, str) for x in aliases):
        raise ValueError("invalid aliases")
    for application in card.get("applications", []):
        if not isinstance(application.get("task_zh", ""), str):
            raise ValueError("invalid application task")
        keywords = application.get("keywords", [])
        if not isinstance(keywords, list) or any(not isinstance(x, str) for x in keywords):
            raise ValueError("invalid application keywords")
    fields = card.get("field_evidence", {})
    if not isinstance(fields, dict) or any(
        not isinstance(refs, list) or any(not isinstance(ref, dict) for ref in refs)
        for refs in fields.values()
    ):
        raise ValueError("invalid field_evidence")


def _walk_refs(value):
    if isinstance(value, dict):
        if "relative_path" in value or ("quote" in value and "source_sha256" in value):
            yield value
        for child in value.values():
            yield from _walk_refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_refs(child)


def _card_refs(card, sources):
    rows = set()
    for ref in _walk_refs(card):
        relative = _relative_path(ref.get("relative_path"))
        source = sources.get(relative)
        if source is None:
            raise ValueError(f"unregistered citation: {relative}")
        sha = ref.get("source_sha256")
        if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
            raise ValueError(f"unknown citation SHA256: {relative}")
        if not isinstance(source["sha256"], str) or sha.lower() != source["sha256"].lower():
            raise ValueError(f"stale citation SHA256: {relative}")
        if ref.get("source_id", source["id"]) != source["id"]:
            raise ValueError(f"citation source_id/path mismatch: {relative}")
        if "active" in source.keys() and source["active"] != 1:
            raise ValueError(f"inactive citation source: {relative}")
        verification = ref.get("original_quote_verification")
        inherited_sha = verification.get("source_sha256") if isinstance(verification, dict) else None
        if not isinstance(inherited_sha, str) or inherited_sha.lower() != sha.lower():
            raise ValueError(f"missing/inconsistent inherited original quote verification: {relative}")
        _required_text(verification.get("method"), "verification method")
        quote_hash = verification.get("quote_identity_sha256")
        if not isinstance(quote_hash, str) or not _SHA256.fullmatch(quote_hash):
            raise ValueError(f"invalid inherited quote identity: {relative}")
        locator = ref.get("locator")
        if locator is None:
            page = ref.get("page")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise ValueError(f"citation has no locator: {relative}")
            locator = f"page {page}"
        _required_text(locator, "locator")
        quote = _required_text(ref.get("quote"), "quote")
        rows.add((card["id"], source["id"], relative, locator, sha, quote))
    if not rows:
        raise ValueError(f"published card has no registered evidence: {card['id']}")
    return sorted(rows)


def _search_text(card):
    # Exclude full source quotes and audit prose from bounded dense inputs.
    values = [card["name"][:800], card["brand"][:200], card["category"][:200],
              " ".join(card["models"])[:1600], " ".join(card.get("aliases", []))[:800],
              card.get("summary_zh", "")[:2500]]
    for application in card.get("applications", [])[:20]:
        values.append(str(application.get("task_zh", ""))[:240])
        values.append(" ".join(str(x) for x in application.get("keywords", []))[:240])
    for spec in card.get("specifications", [])[:40]:
        values.append(" ".join(str(spec.get(key, "")) for key in ("name", "value", "unit", "conditions"))[:240])
    return "\n".join(value for value in values if value)[:16000]


def _build_catalog(evidence_path, catalog_path, cards, snapshot_id):
    with closing(_readonly(evidence_path)) as evidence:
        columns = {row[1] for row in evidence.execute("PRAGMA table_info(sources)")}
        if not {"id", "relative_path", "sha256", "status"} <= columns:
            raise ValueError("unsupported source database schema")
        sources = {row["relative_path"]: row for row in evidence.execute("SELECT * FROM sources")}
        statuses = dict(evidence.execute("SELECT status,count(*) FROM sources GROUP BY status"))
        chunk_count = evidence.execute("SELECT count(*) FROM chunks").fetchone()[0]
        kinds = Counter(card.get("record_kind") for card in cards if isinstance(card, dict))
        coverage = {"files": len(sources), "indexed_chunks": chunk_count,
                    "statuses": statuses, "imported_cards": len(cards),
                    "model_count": kinds["model"], "family_count": kinds["family"],
                    "vector_scope": "product_cards", "snapshot_id": snapshot_id,
                    "problems": {key: value for key, value in statuses.items() if key != "parsed"},
                    "original_quote_verification": "inherited; not newly certified"}
        with closing(sqlite3.connect(catalog_path)) as catalog:
            catalog.executescript(_SCHEMA)
            seen = set()
            for card in cards:
                _validate_card(card, seen)
                refs = _card_refs(card, sources)
                search_text = _search_text(card)
                catalog.execute("INSERT INTO cards VALUES(?,?,?,?,?,?,?,?)", (
                    card["id"], card["brand"], card["category"], card["name"],
                    _json(card["models"]), card.get("summary_zh", ""), search_text, _json(card)))
                catalog.execute("INSERT INTO card_fts(tokens,card_id) VALUES(?,?)", (
                    " ".join(tokens(search_text)), card["id"]))
                catalog.executemany("INSERT INTO refs VALUES(?,?,?,?,?,?)", refs)
            catalog.executemany("INSERT INTO meta VALUES(?,?)", (
                ("snapshot_id", snapshot_id), ("schema_version", "1"), ("coverage", _json(coverage))))
            catalog.commit()
    return coverage


def build_snapshot(source_db, cards_path, output_dir) -> dict:
    """Atomically publish a new snapshot; all input SQLite access is read-only.

    Existing output paths are rejected, including empty directories. Failure
    removes only this operation's fresh staging directory. The returned
    manifest contains artifact digests, never physical original-source paths.
    """
    source_db, cards_path, output_dir = map(Path, (source_db, cards_path, output_dir))
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"snapshot output already exists: {output_dir}")
    if not source_db.is_file() or not cards_path.is_file():
        raise FileNotFoundError("source database and published cards must exist")
    raw_cards = cards_path.read_bytes()
    try:
        cards = json.loads(raw_cards.decode("utf-8-sig"), parse_constant=_reject_constant,
                           object_pairs_hook=_unique_object)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("malformed published card JSON") from exc
    if not isinstance(cards, list) or not cards:
        raise ValueError("published cards must be a nonempty JSON list")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", suffix=".tmp", dir=output_dir.parent))
    try:
        evidence_path = staging / "evidence.sqlite"
        with closing(_readonly(source_db)) as source, closing(sqlite3.connect(evidence_path)) as target:
            source.backup(target, pages=4096)
        snapshot_id = uuid4().hex
        coverage = _build_catalog(evidence_path, staging / "catalog.sqlite", cards, snapshot_id)
        manifest = {"schema_version": 1, "snapshot_id": snapshot_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "files": {name: _digest(staging / name) for name in ("evidence.sqlite", "catalog.sqlite")},
                    "coverage": coverage, "publication_sha256": hashlib.sha256(raw_cards).hexdigest(),
                    "publication_verification": "inherited; registered source hashes checked; originals not reopened"}
        (staging / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8")
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"snapshot output already exists: {output_dir}")
        staging.rename(output_dir)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)
