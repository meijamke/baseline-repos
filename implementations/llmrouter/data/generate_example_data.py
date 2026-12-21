"""Deterministic generator for the bundled offline example dataset.

Produces, in this directory, the three files the package loads:

* ``llm_candidates.json`` — 3 candidate endpoints whose metadata (name, size,
  input/output price) is copied verbatim from upstream
  ``data/example_data/llm_candidates/default_llm.json`` (MIT).
* ``queries.json`` — query text plus a deterministic 8-d embedding per query.
* ``routing_train.jsonl`` / ``routing_test.jsonl`` — long-form routing rows
  (``query_id`` / ``model_name`` / ``performance`` / ``token_num``).

The query *embeddings* and *performances* are synthetic/illustrative (three
well-separated difficulty clusters: easy / medium / hard) so that both routers
have a learnable boundary offline; the production pipeline would replace them
with Longformer embeddings and real evaluated performances. Re-running this
script reproduces the exact same bytes (fixed seed).
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

SEED = 0
DIM = 8
N_TRAIN_PER_CLUSTER = 20
N_TEST_PER_CLUSTER = 5
CENTER_SCALE = 2.5
NOISE_SIGMA = 0.45

# Candidate endpoints (metadata copied from upstream default_llm.json).
CANDIDATES = {
    "qwen2.5-7b-instruct": {
        "size": "7B",
        "feature": "Small, cheap instruction model (device tier).",
        "input_price": 0.20,
        "output_price": 0.20,
        "model": "qwen/qwen2.5-7b-instruct",
        "service": "NVIDIA",
        "api_endpoint": "https://integrate.api.nvidia.com/v1",
    },
    "llama-3.3-nemotron-super-49b-v1": {
        "size": "49B",
        "feature": "Mid-size high-accuracy model (edge tier).",
        "input_price": 0.90,
        "output_price": 0.90,
        "model": "nvidia/llama-3.3-nemotron-super-49b-v1",
        "service": "NVIDIA",
        "api_endpoint": "https://integrate.api.nvidia.com/v1",
    },
    "llama3-70b-instruct": {
        "size": "70B",
        "feature": "Large, most capable model (cloud tier).",
        "input_price": 0.90,
        "output_price": 0.90,
        "model": "meta/llama3-70b-instruct",
        "service": "NVIDIA",
        "api_endpoint": "https://integrate.api.nvidia.com/v1",
    },
}

# Chain order = the three tiers above, cheapest/weakest first.
TIER_NAMES = list(CANDIDATES.keys())

# Three difficulty clusters. ``quality`` is the observed per-tier performance on
# that cluster: easy -> small suffices; medium -> escalate to mid; hard -> only
# the large tier succeeds.
CLUSTERS = {
    "easy": {
        "quality": [1.0, 0.95, 0.92],
        "token_num": 70,
        "texts": [
            "What is the capital of France?",
            "Summarize this sentence in one word: 'The cat sat on the mat.'",
            "What is 12 + 7?",
            "Name a primary color.",
            "Convert 1 kilogram to grams.",
            "Who wrote 'Romeo and Juliet'?",
            "What is the freezing point of water in Celsius?",
            "Define the word 'apple'.",
            "How many sides does a triangle have?",
            "What color is the sky on a clear day?",
        ],
    },
    "medium": {
        "quality": [0.3, 1.0, 0.95],
        "token_num": 220,
        "texts": [
            "Explain how photosynthesis works in plants.",
            "Describe the water cycle in three steps.",
            "Compare and contrast HTTP and HTTPS.",
            "Explain the difference between velocity and acceleration.",
            "How does a transformer neural network use attention?",
            "Explain the concept of opportunity cost.",
            "Describe how vaccines work in the immune system.",
            "What causes the seasons on Earth?",
            "Explain how a relational database index works.",
            "Summarize the plot of a short story.",
        ],
    },
    "hard": {
        "quality": [0.1, 0.4, 1.0],
        "token_num": 380,
        "texts": [
            "Prove that there are infinitely many prime numbers.",
            "Derive the quadratic formula from completing the square.",
            "Write a rigorous epsilon-delta proof of a rational function's limit.",
            "Prove the undecidability of the halting problem via diagonalization.",
            "Explain the proof of the Riemann rearrangement theorem.",
            "Derive the Navier-Stokes energy inequality in three dimensions.",
            "Design a lock-free concurrent data structure and prove linearizability.",
            "Explain the Langlands program for a general mathematical audience.",
            "Derive Einstein's field equations from the Einstein-Hilbert action.",
            "Solve a system of nonlinear differential equations and justify stability.",
        ],
    },
}

CLUSTER_ORDER = ["easy", "medium", "hard"]


def _centers() -> dict[str, np.ndarray]:
    # Mutually-orthogonal cluster centres give near-zero cross-cluster cosine
    # similarity, so the KNN/cascade boundary is cleanly learnable.
    base = np.eye(DIM)[: len(CLUSTER_ORDER)]
    return {name: base[i] * CENTER_SCALE for i, name in enumerate(CLUSTER_ORDER)}


def _build_queries(rng: np.random.RandomState) -> list[dict]:
    centers = _centers()
    queries: list[dict] = []
    next_id = 0
    for name in CLUSTER_ORDER:
        cfg = CLUSTERS[name]
        texts = cfg["texts"]
        n = N_TRAIN_PER_CLUSTER + N_TEST_PER_CLUSTER
        for i in range(n):
            emb = centers[name] + rng.randn(DIM) * NOISE_SIGMA
            queries.append(
                {
                    "id": next_id,
                    "query": texts[i % len(texts)],
                    "embedding": [round(float(v), 6) for v in emb],
                }
            )
            next_id += 1
    return queries


def _build_rows(queries: list[dict], *, test: bool) -> list[dict]:
    rows: list[dict] = []
    per_cluster = N_TEST_PER_CLUSTER if test else N_TRAIN_PER_CLUSTER
    start = 0 if not test else N_TRAIN_PER_CLUSTER
    for name in CLUSTER_ORDER:
        cfg = CLUSTERS[name]
        base_id = CLUSTER_ORDER.index(name) * (N_TRAIN_PER_CLUSTER + N_TEST_PER_CLUSTER)
        for offset in range(start, start + per_cluster):
            qid = base_id + offset
            for tier_idx, tier_name in enumerate(TIER_NAMES):
                rows.append(
                    {
                        "query_id": qid,
                        "model_name": tier_name,
                        "performance": cfg["quality"][tier_idx],
                        "token_num": cfg["token_num"] + offset,
                    }
                )
    return rows


def _write_json(path: str, data: object) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def _write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    rng = np.random.RandomState(SEED)
    queries = _build_queries(rng)

    _write_json(os.path.join(HERE, "llm_candidates.json"), CANDIDATES)
    _write_json(os.path.join(HERE, "queries.json"), {"queries": queries})
    _write_jsonl(os.path.join(HERE, "routing_train.jsonl"), _build_rows(queries, test=False))
    _write_jsonl(os.path.join(HERE, "routing_test.jsonl"), _build_rows(queries, test=True))
    print(
        f"Wrote example data to {HERE}: "
        f"{len(queries)} queries, "
        f"{len(_build_rows(queries, test=False))} train rows, "
        f"{len(_build_rows(queries, test=True))} test rows."
    )


if __name__ == "__main__":
    main()
