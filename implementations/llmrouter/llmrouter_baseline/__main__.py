"""Offline demo CLI.

Runs the two paradigms on the bundled example data (no network, no model
download): it fits the KNN router and the cascade router on the training split,
then routes the held-out test split and prints each decision.

Usage::

    python -m llmrouter_baseline
"""

from __future__ import annotations

import os
import sys

from .cascade import CascadeRouter
from .dataset import build_dataset, load_queries, load_routing_rows
from .endpoints import EndpointChain, load_llm_candidates
from .knn import KNNRouter

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def _load() -> tuple[EndpointChain, object, object]:
    candidates = load_llm_candidates(os.path.join(_DATA_DIR, "llm_candidates.json"))
    chain = EndpointChain.from_candidates(candidates)
    queries = load_queries(os.path.join(_DATA_DIR, "queries.json"))
    train_rows = load_routing_rows(os.path.join(_DATA_DIR, "routing_train.jsonl"))
    train = build_dataset(queries, train_rows, chain)
    test_rows = load_routing_rows(os.path.join(_DATA_DIR, "routing_test.jsonl"))
    test = build_dataset(queries, test_rows, chain)
    return chain, train, test


def main(argv: list[str] | None = None) -> int:
    chain, train, test = _load()

    knn = KNNRouter(chain, n_neighbors=5, weights="uniform", metric="cosine")
    knn.fit(train.X, train.best_model)

    # deterministic labels (1[q_i >= best]) give clean 0/1 boundary for the
    # offline demo; upstream's shipped default is `probabilistic` (see README).
    cascade = CascadeRouter(chain, mode="deterministic", threshold=0.5)
    cascade.fit(train.X, train.quality)

    print("Cascade chain (cheapest -> strongest):", " -> ".join(chain.names))
    print()
    print(f"{'query':<58} {'knn':<26} {'cascade':<26} escalation")
    print("-" * 130)
    for text, x, best in zip(test.query_texts, test.X, test.best_model):
        knn_choice = knn.route_single(x)
        decision = cascade.route(x)
        print(
            f"{text[:56]:<58} {knn_choice:<26} {decision.selected:<26} "
            f"{' -> '.join(decision.escalation_path)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
