"""Offline query embedding.

Upstream embeds query text with a Longformer model
(``llmrouter/utils/embeddings.py::get_longformer_embedding``), which requires
downloading a pretrained checkpoint. For offline reproducibility this module
provides a deterministic, pure-numpy ``HashingEmbedder`` as an offline
fallback. It is NOT part of the upstream routing strategy: the router core only
consumes an embedding vector, so any ``Embedder`` (including precomputed
Longformer features) can be supplied instead.
"""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

from .decisions import Embedder

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NGRAM_SIZES = (3, 4)
_BIAS_FEATURE = b"<bias>"


def _feature_ints(text: str) -> list[bytes]:
    features = [_BIAS_FEATURE]
    lowered = text.lower()
    features.extend(tok.encode("utf-8") for tok in _TOKEN_RE.findall(lowered))
    # Character n-grams add a small amount of robustness to token reordering.
    compact = "".join(_TOKEN_RE.findall(lowered))
    for n in _NGRAM_SIZES:
        features.extend(
            compact[i : i + n].encode("utf-8")
            for i in range(max(0, len(compact) - n + 1))
        )
    return features


class HashingEmbedder:
    """Deterministic, offline, pure-numpy hashing embedder.

    Mirrors the "feature hashing + L2 normalisation" scheme used by the
    semantic-router offline fallback in this repo, so that identical text yields
    identical embeddings across processes and machines without a downloaded
    model, any network access, or a paid API.
    """

    def __init__(self, dim: int = 256, seed: bytes = b"llmrouter-baseline"):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.seed = seed

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for r, text in enumerate(texts):
            vec = out[r]
            for feature in _feature_ints(text):
                digest = hashlib.blake2b(self.seed + b"\x00" + feature, digest_size=8).digest()
                idx = int.from_bytes(digest, "big") % self.dim
                sign = 1.0 if digest[0] & 1 else -1.0
                vec[idx] += sign
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return out / norm

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed(texts)


def embed_queries(texts: Sequence[str], embedder: Embedder | None = None) -> np.ndarray:
    """Embed a sequence of query strings with the given (or default) embedder."""
    if embedder is None:
        embedder = HashingEmbedder()
    arr = np.asarray(embedder.embed(texts), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] != len(texts):
        raise ValueError("embedder returned an unexpected number of rows")
    return arr