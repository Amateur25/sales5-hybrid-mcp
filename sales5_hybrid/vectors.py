"""Build immutable card vectors and verify them before serving."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validate(matrix, rows, dimension, *, normalized=False):
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        raise ValueError('Invalid vector dimension')
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
        raise ValueError('Invalid vector row_count')
    matrix = np.asarray(matrix)
    if matrix.shape != (rows, dimension) or not np.issubdtype(matrix.dtype, np.floating):
        raise ValueError('Vector shape/dimension or dtype mismatch')
    if not np.isfinite(matrix).all():
        raise ValueError('Vectors must be finite')
    # Accumulate in float64 so finite but large boundary values cannot overflow.
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if np.any(norms <= 0):
        raise ValueError('Vectors must have nonzero norm')
    if normalized:
        if matrix.dtype != np.float32 or not np.allclose(norms, 1., rtol=1e-4, atol=1e-5):
            raise ValueError('Stored vectors must be normalized float32')
        return matrix
    return (matrix.astype(np.float64) / norms[:, None]).astype(np.float32)


def build_vectors(index_dir, embedder):
    """Publish vectors only after validation; never replace a published generation."""
    index_dir = Path(index_dir).resolve()
    artifact_names = ('vectors.npy', 'vector_ids.json', 'vectors.json')
    if any((index_dir / name).exists() for name in artifact_names):
        raise FileExistsError('Vector artifacts already exist; build a new snapshot directory')
    lock = index_dir / '.vectors-build.lock'
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    staging = None
    published = []
    try:
        if any((index_dir / name).exists() for name in artifact_names):
            raise FileExistsError('Vector artifacts already exist')
        with sqlite3.connect((index_dir / 'catalog.sqlite').as_uri() + '?mode=ro', uri=True) as conn:
            row = conn.execute("SELECT value FROM meta WHERE key='snapshot_id'").fetchone()
            if not row or not isinstance(row[0], str) or not row[0]:
                raise ValueError('Missing catalog snapshot_id')
            snapshot_id = row[0]
            cards = conn.execute('SELECT id,search_text FROM cards ORDER BY id').fetchall()
        if not isinstance(embedder.identity, str) or not embedder.identity:
            raise ValueError('Missing model identity')
        ids = [card[0] for card in cards]
        if len(set(ids)) != len(ids) or not all(isinstance(key, str) and key for key in ids):
            raise ValueError('Invalid card IDs')
        if not all(isinstance(card[1], str) for card in cards):
            raise ValueError('Invalid card search_text')
        matrix = _validate(embedder.embed_documents([card[1] for card in cards]), len(ids), embedder.dimension)
        staging = Path(tempfile.mkdtemp(prefix='.vectors-', dir=index_dir))
        np.save(staging / 'vectors.npy', matrix, allow_pickle=False)
        (staging / 'vector_ids.json').write_text(json.dumps(ids, ensure_ascii=False), encoding='utf-8')
        metadata = {
            'snapshot_id': snapshot_id,
            'model_identity': embedder.identity,
            'dimension': embedder.dimension,
            'row_count': len(ids),
            'vectors_sha256': _sha256(staging / 'vectors.npy'),
            'ids_sha256': _sha256(staging / 'vector_ids.json'),
        }
        (staging / 'vectors.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        load_vectors(staging, snapshot_id, embedder.identity)
        # Manifest is the commit marker. Readers cannot accept incomplete output.
        for name in artifact_names:
            os.replace(staging / name, index_dir / name)
            published.append(index_dir / name)
        return metadata
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        os.close(lock_fd)
        lock.unlink(missing_ok=True)


def load_vectors(index_dir, expected_snapshot_id, expected_model_identity=None):
    """Return (ordered IDs, read-only float32 matrix, verified metadata)."""
    index_dir = Path(index_dir)
    metadata = json.loads((index_dir / 'vectors.json').read_text(encoding='utf-8'))
    if not isinstance(metadata, dict) or metadata.get('snapshot_id') != expected_snapshot_id:
        raise ValueError('Vector snapshot mismatch')
    identity = metadata.get('model_identity')
    if not isinstance(identity, str) or not identity or (expected_model_identity is not None and identity != expected_model_identity):
        raise ValueError('Vector model identity mismatch')
    for filename, key in [('vectors.npy', 'vectors_sha256'), ('vector_ids.json', 'ids_sha256')]:
        if _sha256(index_dir / filename) != metadata.get(key):
            raise ValueError(f'Vector artifact hash mismatch: {filename}')
    ids = json.loads((index_dir / 'vector_ids.json').read_text(encoding='utf-8'))
    if not isinstance(ids, list) or not all(isinstance(key, str) and key for key in ids) or len(set(ids)) != len(ids):
        raise ValueError('Invalid or duplicate vector IDs')
    if len(ids) != metadata.get('row_count'):
        raise ValueError('Vector IDs row_count mismatch')
    matrix = np.load(index_dir / 'vectors.npy', allow_pickle=False)
    matrix = _validate(matrix, metadata.get('row_count'), metadata.get('dimension'), normalized=True)
    matrix.flags.writeable = False
    return ids, matrix, metadata
