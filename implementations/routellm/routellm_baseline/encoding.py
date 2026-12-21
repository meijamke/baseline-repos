"""Offline, deterministic observation embeddings for the RouteLLM baseline.

RouteLLM's routers assume the observation (prompt/query) is already embedded. The
official checkpoints use the OpenAI ``text-embedding-3-small`` embedding (``1536``
dims); the fine-tuning scripts in ``routellm/routers/…/generate_embeddings.py`` are
likewise a paid-API step that only ever runs once.

This module replaces that paid step with a fully local, deterministic embedder so
the whole baseline is offline-reproducible with zero network access:

* :class:`HashingEmbedder` — signed feature hashing (``blake2b``, fixed seed, L2
  normalisation) over word tokens and character n-grams. No download, no API, no
  real device; identical text produces identical vectors across runs/machines.
* :class:`LocalModelEmbedder` — an optional adapter around a locally cached
  ``sentence-transformers`` model (the local-weight path). Imported lazily so the
  package stays importable without it.

A single text is always returned as an ``[1, dim]`` matrix via :meth:`encode`;
:meth:`encode_one` unwraps it back to a 1-D ``float64`` array.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Turns a batch of observations into an ``[n, dim]`` float matrix."""

    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        ...


class HashingEmbedder:
    """Deterministic local text embedder using signed feature hashing.

    Text is decomposed into word tokens and character n-grams; each feature is
    hashed with ``blake2b`` under a fixed seed (independent of Python's per-process
    hash seed) into a fixed-width vector with a +/-1 sign, then L2-normalised.
    Cosine similarity therefore lives in ``[-1, 1]``.
    """

    def __init__(
        self,
        dim: int = 128,
        ngram: tuple[int, int] = (3, 4),
        include_words: bool = True,
        seed: bytes = b"routellm-baseline",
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
        """Embed ``texts`` into an ``[n, dim]`` L2-normalised ``float64`` matrix."""
        mat = np.zeros((len(texts), self.dim), dtype=np.float64)
        for i, text in enumerate(texts):
            for feat in self._features(text):
                d = self._digest(feat)
                mat[i, d % self.dim] += 1.0 if (d >> 63) & 1 else -1.0
        norms = np.linalg.norm(mat, axis=1)
        norms[norms == 0.0] = 1.0
        return mat / norms[:, None]

    def encode_one(self, text: str) -> np.ndarray:
        """Embed a single text into a 1-D ``float64`` array of length ``dim``."""
        return np.asarray(self.encode([text])[0], dtype=np.float64)


class LocalModelEmbedder:
    """Optional adapter around a locally cached ``sentence-transformers`` model.

    The model is downloaded once and then served from the local cache (offline).
    Not required for the default hashing path or the tests; install the extra with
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
                "HashingEmbedder. To use a locally cached model run "
                "`pip install -r requirements-local.txt` first."
            ) from err
        self._model = SentenceTransformer(model_name, device=device, **kwargs)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self._model.encode(list(texts)), dtype=np.float64)

    def encode_one(self, text: str) -> np.ndarray:
        return np.asarray(self.encode([text])[0], dtype=np.float64)