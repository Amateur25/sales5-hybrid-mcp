import os
from pathlib import Path

import numpy as np
import pytest

from sales5_hybrid.embeddings import LocalEmbedder


def test_missing_model_is_an_offline_error(tmp_path, monkeypatch):
    import httpx
    monkeypatch.setattr(httpx, 'get', lambda *a, **kw: pytest.fail('offline loading attempted network access'))
    with pytest.raises((ValueError, FileNotFoundError), match='model|Model|prepare'):
        LocalEmbedder(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_modified_model_is_rejected_before_inference(tmp_path):
    (tmp_path / 'model.json').write_text('{"files":{}}', encoding='utf-8')
    with pytest.raises(ValueError, match='model|Model|metadata'):
        LocalEmbedder(tmp_path)


MODEL_DIR = Path(os.environ.get('SALES5_HYBRID_MODEL_DIR', Path(__file__).resolve().parents[1] / 'data/models/e5-small'))


@pytest.mark.skipif(not (MODEL_DIR / 'model.json').exists(), reason='run explicit prepare-model before real model integration smoke')
def test_real_offline_model_finds_chinese_query_in_english_documents(monkeypatch):
    import httpx
    monkeypatch.setattr(httpx, 'get', lambda *a, **kw: pytest.fail('offline inference attempted download'))
    embedder = LocalEmbedder(MODEL_DIR)
    documents = embedder.embed_documents([
        'A photodetector converts incoming light into an electrical signal.',
        'A motorized translation stage moves a sample precisely along a linear axis.',
        'A vacuum pump removes gas from a sealed chamber.',
    ])
    query = embedder.embed_query('把光转换成电信号的器件')
    assert documents.shape == (3, 384)
    assert documents.dtype == np.float32 and query.dtype == np.float32
    assert np.isfinite(documents).all() and np.isfinite(query).all()
    np.testing.assert_allclose(np.linalg.norm(documents, axis=1), 1., atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(query), 1., atol=1e-5)
    assert int(np.argmax(documents @ query)) == 0
    assert embedder.embed_documents([]).shape == (0, 384)
    with pytest.raises(ValueError):
        embedder.embed_query('')
