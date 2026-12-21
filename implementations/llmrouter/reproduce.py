"""Offline reproduction script for the LLMRouter baseline.

Full pipeline, deterministic and network-free:

1. load candidate endpoints + bundled routing data (see ``data/``);
2. fit the KNN router (router paradigm) and the cascade router (cascade
   paradigm) on the training split;
3. save weights, reload them, and route the held-out test split;
4. assert the reloaded routers reproduce the freshly-fitted decisions bit for
   bit, then print results plus a SHA-256 digest of the canonical outputs — so
   re-running this script yields the exact same digest.

Usage (from ``implementations/llmrouter/``)::

    python reproduce.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llmrouter_baseline import (  # noqa: E402
    CascadeRouter,
    EndpointChain,
    KNNRouter,
    build_dataset,
    load_llm_candidates,
    load_queries,
    load_routing_rows,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "out")


def _load():
    candidates = load_llm_candidates(os.path.join(DATA_DIR, "llm_candidates.json"))
    chain = EndpointChain.from_candidates(candidates)
    queries = load_queries(os.path.join(DATA_DIR, "queries.json"))
    train = build_dataset(
        queries, load_routing_rows(os.path.join(DATA_DIR, "routing_train.jsonl")), chain
    )
    test = build_dataset(
        queries, load_routing_rows(os.path.join(DATA_DIR, "routing_test.jsonl")), chain
    )
    return chain, train, test


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    chain, train, test = _load()

    # --- router paradigm -------------------------------------------------
    knn = KNNRouter(chain, n_neighbors=5, weights="uniform", metric="cosine")
    knn.fit(train.X, train.best_model)

    # --- cascade paradigm ------------------------------------------------
    cascade = CascadeRouter(chain, mode="deterministic", threshold=0.5)
    cascade.fit(train.X, train.quality)

    # --- save / reload weights ------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)
    knn_path = os.path.join(OUT_DIR, "knnrouter.npz")
    cascade_path = os.path.join(OUT_DIR, "cascade_router.json")
    knn.save(knn_path)
    cascade.save(cascade_path)

    knn2 = KNNRouter.load(knn_path, chain)
    cascade2 = CascadeRouter.load(cascade_path, chain)

    # --- route test split, collect canonical outputs ---------------------
    lines = []
    knn_ok = cascade_ok = 0
    for text, x, best in zip(test.query_texts, test.X, test.best_model):
        k1 = knn.route_single(x)
        k2 = knn2.route_single(x)
        if k1 != k2:
            raise AssertionError("KNN weights did not reproduce after reload")
        d1 = cascade.route(x)
        d2 = cascade2.route(x)
        if d1.selected != d2.selected or d1.escalation_path != d2.escalation_path:
            raise AssertionError("cascade weights did not reproduce after reload")

        knn_ok += 1 if k1 == best else 0
        cascade_ok += 1 if d1.selected == best else 0
        lines.append(
            json.dumps(
                {
                    "query": text,
                    "knn": k1,
                    "cascade": d1.selected,
                    "escalation": d1.escalation_path,
                },
                ensure_ascii=False,
            )
        )

    canonical = "\n".join(lines)
    digest = _digest(canonical)

    print(f"chain              : {' -> '.join(chain.names)}")
    print(f"train/test queries : {len(train.X)} / {len(test.X)}")
    print(f"KNN accuracy       : {knn_ok}/{len(test.X)}")
    print(f"cascade accuracy   : {cascade_ok}/{len(test.X)}")
    print(f"weights saved      : {knn_path}")
    print(f"                     {cascade_path}")
    print(f"canonical digest   : {digest}")
    print()
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())