"""Pinned multilingual E5 embeddings. Loading and inference never use the network."""

import hashlib
import json
import os
from pathlib import Path
import threading

import numpy as np


MODEL_REPO = 'Xenova/multilingual-e5-small'
MODEL_REVISION = '761b726dd34fb83930e26aab4e9ac3899aa1fa78'
MODEL_FILES = {
    'onnx/model_quantized.onnx': 'f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193',
    'tokenizer.json': '0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39',
}
MODEL_IDENTITY = (f'{MODEL_REPO}@{MODEL_REVISION}:quantized-onnx:'
                  + ':'.join(MODEL_FILES.values()) + ':masked-mean-l2:e5-prefix:512:v1')


def _default_dir():
    return Path(os.environ.get('SALES5_HYBRID_MODEL_DIR', Path(__file__).resolve().parents[1] / 'data/models/e5-small'))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata():
    return {'model_repository': MODEL_REPO, 'revision': MODEL_REVISION,
            'identity': MODEL_IDENTITY, 'dimension': 384,
            'files': MODEL_FILES, 'pooling': 'attention-mask mean, L2 normalization',
            'query_prefix': 'query: ', 'document_prefix': 'passage: ', 'max_tokens': 512}


def prepare_model(model_dir=None):
    """Explicitly download pinned public model assets, verifying every SHA256.

    No corpus data is sent. Existing verified files are reused; modified assets
    fail closed. Only this opt-in function imports the HTTP download dependency.
    """
    import httpx

    model_dir = Path(model_dir) if model_dir is not None else _default_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    for relative, expected_hash in MODEL_FILES.items():
        target = model_dir / relative
        if target.exists():
            if _sha256(target) != expected_hash:
                raise ValueError(f'Model hash mismatch: {relative}')
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + '.part')
        for attempt in range(3):
            try:
                with httpx.stream('GET', f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{relative}',
                                  follow_redirects=True, timeout=120.) as response:
                    response.raise_for_status()
                    with partial.open('wb') as stream:
                        for chunk in response.iter_bytes(1024 * 1024):
                            stream.write(chunk)
                if _sha256(partial) != expected_hash:
                    raise ValueError(f'Model download hash mismatch: {relative}')
                os.replace(partial, target)
                break
            except (httpx.HTTPError, OSError):
                partial.unlink(missing_ok=True)
                if attempt == 2:
                    raise
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
    metadata = _metadata()
    partial_metadata = model_dir / 'model.json.part'
    partial_metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(partial_metadata, model_dir / 'model.json')
    return metadata


class LocalEmbedder:
    """CPU-only ONNX inference, two threads and bounded token/batch sizes."""

    identity = MODEL_IDENTITY
    dimension = 384

    def __init__(self, model_dir=None):
        model_dir = Path(model_dir) if model_dir is not None else _default_dir()
        metadata_path = model_dir / 'model.json'
        if not metadata_path.is_file():
            raise FileNotFoundError(f'Local model missing; run prepare-model first: {model_dir}')
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if metadata != _metadata():
            raise ValueError('Model metadata mismatch; prepare the pinned model separately')
        for relative, expected_hash in MODEL_FILES.items():
            if _sha256(model_dir / relative) != expected_hash:
                raise ValueError(f'Model hash mismatch: {relative}')
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
        self._tokenizer.enable_truncation(max_length=512)
        self._tokenizer.enable_padding(pad_id=1, pad_token='<pad>')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(str(model_dir / 'onnx/model_quantized.onnx'),
                                             sess_options=options, providers=['CPUExecutionProvider'])
        self._input_names = {entry.name for entry in self._session.get_inputs()}
        self._lock = threading.Lock()

    def _embed(self, texts, prefix):
        if not isinstance(texts, list) or not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError('Embedding input must be a list of nonempty text strings')
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        batches = []
        with self._lock:
            for start in range(0, len(texts), 8):
                encodings = self._tokenizer.encode_batch([prefix + text for text in texts[start:start + 8]])
                values = {
                    'input_ids': np.array([entry.ids for entry in encodings], dtype=np.int64),
                    'attention_mask': np.array([entry.attention_mask for entry in encodings], dtype=np.int64),
                    'token_type_ids': np.array([entry.type_ids for entry in encodings], dtype=np.int64),
                }
                hidden = self._session.run(None, {key: value for key, value in values.items() if key in self._input_names})[0]
                mask = values['attention_mask'][..., None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                if pooled.shape != (len(encodings), self.dimension) or not np.isfinite(pooled).all() or np.any(norms <= 0):
                    raise ValueError('Model produced invalid embeddings')
                batches.append((pooled / norms).astype(np.float32))
        return np.concatenate(batches, axis=0)

    def embed_documents(self, texts):
        return self._embed(texts, 'passage: ')

    def embed_query(self, text):
        return self._embed([text], 'query: ')[0]
