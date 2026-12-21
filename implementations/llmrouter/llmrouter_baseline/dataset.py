"""Routing-dataset loading and matrix construction.

Upstream keeps three artifacts per split (see
``configs/model_config_train/*.yaml`` and ``llmrouter/data/README.md``):

* ``llm_data`` — candidate endpoints (see :func:`endpoints.load_llm_candidates`);
* ``query_embedding_data`` — precomputed query embeddings (``embedding_id`` -> vector);
* ``routing_data_*`` — long-form rows ``{query, embedding_id, model_name,
  performance, token_num, ...}``.

This replica uses the same split but stores it as three plain, human-readable
files: ``llm_candidates.json``, ``queries.json`` (query text + a deterministic
embedding) and ``routing_train.jsonl`` / ``routing_test.jsonl`` (long-form rows
keyed by ``query_id``). ``build_dataset`` reassembles the dense matrices the two
routers consume.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .endpoints import EndpointChain


@dataclass
class Dataset:
    """Dense routing matrices for one split."""

    X: np.ndarray  # (n_queries, d) query embeddings
    query_texts: List[str]  # (n_queries,)
    quality: np.ndarray  # (n_queries, n_tiers) per-endpoint performance
    best_model: List[str]  # (n_queries,) argmax endpoint per query


def load_queries(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data["queries"])


def load_routing_rows(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_dataset(
    queries: Sequence[dict],
    routing_rows: Sequence[dict],
    chain: EndpointChain,
    require_complete: bool = True,
) -> Dataset:
    """Assemble dense matrices from query metadata and long-form routing rows.

    ``require_complete=True`` mirrors upstream's ``pivot.dropna(...)``: queries
    lacking an observed performance for every tier are dropped.
    """
    q_by_id: Dict[int, dict] = {int(q["id"]): q for q in queries}
    tier_index = {name: i for i, name in enumerate(chain.names)}

    # Accumulate per-(query, tier) performance, then average duplicates
    # (upstream pivots with ``aggfunc="mean"``).
    acc: Dict[Tuple[int, int], List[float]] = {}
    for row in routing_rows:
        qid = int(row["query_id"])
        name = row["model_name"]
        if name not in tier_index:
            raise ValueError(f"routing row references unknown endpoint: {name!r}")
        acc.setdefault((qid, tier_index[name]), []).append(float(row["performance"]))

    ids = sorted({qid for qid, _ in acc})
    if not ids:
        raise ValueError("no routing rows found")

    n = len(ids)
    n_tiers = len(chain)
    quality = np.zeros((n, n_tiers), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    query_texts: List[str] = []
    embeddings: List[np.ndarray] = []
    for r, qid in enumerate(ids):
        q = q_by_id.get(qid)
        if q is None:
            raise ValueError(f"routing row references unknown query id: {qid}")
        emb = np.asarray(q["embedding"], dtype=np.float64)
        embeddings.append(emb)
        query_texts.append(str(q.get("query", "")))
        covered = True
        for tier, name in enumerate(chain.names):
            vals = acc.get((qid, tier))
            if vals:
                quality[r, tier] = float(np.mean(vals))
            else:
                covered = False
        valid[r] = covered

    X = np.stack(embeddings)
    if require_complete:
        keep = np.where(valid)[0]
        if keep.size == 0:
            raise ValueError("no query has complete coverage across all tiers")
        X = X[keep]
        quality = quality[keep]
        query_texts = [query_texts[i] for i in keep]
        n = X.shape[0]

    best_model = [chain.names[int(np.argmax(quality[r]))] for r in range(n)]
    return Dataset(X=X, query_texts=query_texts, quality=quality, best_model=best_model)