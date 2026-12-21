"""Embedding encoders for the semantic-router baseline.

The default :class:`HashingEmbedder` is a deterministic, local, feature-hashing
embedder: no downloaded model, no paid API, no real device, no network. It is the
encoder used throughout the test suite so the whole baseline reproduces offline.

:class:`SentenceTransformerEmbedder` is an optional adapter around the local
`sentence-transformers` models (the upstream library's ``[local]`` path). It only
imports the library when instantiated, so the baseline stays importable without
it. After the first download the model is cached locally and runs offline.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")


class Encoder(Protocol):
    """Anything that turns a batch of texts into a float matrix ``[n, dim]``."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        ...


class HashingEmbedder:
    """Deterministic local text embedder using signed feature hashing.

    Text is decomposed into word tokens and character n-grams, each feature is
    hashed (``blake2b`` with a fixed seed, so the result does not depend on
    Python's per-process hash seed) into a fixed-width vector with a +/-1 sign,
    and the final row is L2-normalised. Cosine similarity therefore lives in
    ``[-1, 1]``, higher = more similar, and identical text gives identical
    vectors across runs and machines.
    """

    def __init__(
        self,
        dim: int = 256,
        ngram: tuple[int, int] = (3, 4),
        include_words: bool = True,
        seed: bytes = b"semantic-router-baseline",
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if ngram[0] < 1 or ngram[1] < ngram[0]:
            raise ValueError("ngram must be (lo, hi) with 1 <= lo <= hi")
        self.dim = int(dim)
        self.ngram = tuple(ngram)
        self.include_words = bool(include_words)
        self.seed = bytes(seed)

    def _features(self, text: str) -> list[str]:
        text = text.strip().lower()
        features: list[str] = []
        if self.include_words:
            features.extend(_WORD_RE.findall(text))
        collapsed = " ".join(text.split())
        lo, hi = self.ngram
        for n in range(lo, hi + 1):
            if len(collapsed) < n:
                if collapsed:
                    features.append(collapsed)
                continue
            features.extend(collapsed[i : i + n] for i in range(len(collapsed) - n + 1))
        return features

    def _digest(self, feature: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(self.seed + feature.encode("utf-8"), digest_size=8).digest(),
            "little",
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` into an ``[n, dim]`` L2-normalised float matrix."""
        mat = np.zeros((len(texts), self.dim), dtype=np.float64)
        for i, text in enumerate(texts):
            for feat in self._features(text):
                d = self._digest(feat)
                mat[i, d % self.dim] += 1.0 if (d >> 63) & 1 else -1.0
        norms = np.linalg.norm(mat, axis=1)
        norms[norms == 0.0] = 1.0
        return mat / norms[:, None]


class SentenceTransformerEmbedder:
    """Optional adapter around a local ``sentence-transformers`` model.

    Models are downloaded once and then served from the local cache (offline).
    Not needed for the default path or the tests; install the extra with
    ``pip install -r requirements-local.txt``.
    """

    def __init__(
        self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu", **kwargs: object
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as err:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is not installed; the offline default is "
                "HashingEmbedder. To use a cached local model run "
                "`pip install -r requirements-local.txt` first."
            ) from err
        self._model = SentenceTransformer(model_name, device=device, **kwargs)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self._model.encode(list(texts)), dtype=np.float64)