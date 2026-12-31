import hashlib
import json
import sqlite3

import numpy as np
import pytest

from sales5_hybrid.vectors import build_vectors, load_vectors


class BoundaryEmbedder:
    identity = 'test-boundary-v1'
    dimension = 2

    def embed_documents(self, texts):
        return np.array([[3., 4.] if text == 'first' else [0., 2.] for text in texts], dtype=np.float32)


@pytest.fixture
def index(tmp_path):
    with sqlite3.connect(tmp_path / 'catalog.sqlite') as conn:
        conn.executescript('CREATE TABLE cards(id TEXT PRIMARY KEY, search_text TEXT); CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);')
        conn.execute('INSERT INTO meta VALUES (?,?)', ('snapshot_id', 'snapshot-1'))
        conn.executemany('INSERT INTO cards VALUES (?,?)', [('z', 'second'), ('a', 'first')])
    return tmp_path


def test_vectors_are_sorted_normalized_and_bound_to_snapshot(index):
    result = build_vectors(index, BoundaryEmbedder())
    ids, matrix, metadata = load_vectors(index, 'snapshot-1', 'test-boundary-v1')
    assert ids == ['a', 'z']
    np.testing.assert_allclose(matrix, [[.6, .8], [0., 1.]], atol=1e-6)
    assert matrix.dtype == np.float32
    assert result == metadata
    assert metadata['dimension'] == 2 and metadata['row_count'] == 2
    with pytest.raises(ValueError, match='snapshot'):
        load_vectors(index, 'other-snapshot')
    with pytest.raises(ValueError, match='model'):
        load_vectors(index, 'snapshot-1', 'other-model')


@pytest.mark.parametrize('bad', [np.array([[np.nan, 1.], [0., 1.]]), np.ones((2, 3)), np.zeros((2, 2)), np.ones((1, 2))])
def test_invalid_embedder_output_is_never_published(index, bad):
    embedder = BoundaryEmbedder()
    embedder.embed_documents = lambda texts: bad
    with pytest.raises(ValueError):
        build_vectors(index, embedder)
    assert not (index / 'vectors.json').exists()
    assert not (index / 'vectors.npy').exists()


def test_existing_published_vectors_are_never_overwritten(index):
    build_vectors(index, BoundaryEmbedder())
    original = (index / 'vectors.npy').read_bytes()
    with pytest.raises(FileExistsError):
        build_vectors(index, BoundaryEmbedder())
    assert (index / 'vectors.npy').read_bytes() == original


@pytest.mark.parametrize('artifact', ['vectors.npy', 'vector_ids.json'])
def test_tampered_artifacts_fail_closed(index, artifact):
    build_vectors(index, BoundaryEmbedder())
    with (index / artifact).open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='hash'):
        load_vectors(index, 'snapshot-1')


def test_duplicate_ids_rejected_even_when_checksum_updated(index):
    build_vectors(index, BoundaryEmbedder())
    ids_path = index / 'vector_ids.json'
    ids_path.write_text('["a", "a"]', encoding='utf-8')
    metadata = json.loads((index / 'vectors.json').read_text())
    metadata['ids_sha256'] = hashlib.sha256(ids_path.read_bytes()).hexdigest()
    (index / 'vectors.json').write_text(json.dumps(metadata), encoding='utf-8')
    with pytest.raises(ValueError, match='IDs'):
        load_vectors(index, 'snapshot-1')


def test_non_normalized_loaded_vectors_rejected_with_updated_checksum(index):
    build_vectors(index, BoundaryEmbedder())
    np.save(index / 'vectors.npy', np.ones((2, 2), dtype=np.float32), allow_pickle=False)
    metadata = json.loads((index / 'vectors.json').read_text())
    metadata['vectors_sha256'] = hashlib.sha256((index / 'vectors.npy').read_bytes()).hexdigest()
    (index / 'vectors.json').write_text(json.dumps(metadata), encoding='utf-8')
    with pytest.raises(ValueError, match='normalized'):
        load_vectors(index, 'snapshot-1')
