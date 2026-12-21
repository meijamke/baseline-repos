"""Command-line demo of the RouteLLM baseline.

Builds the three offline routers (MF / BERT / similarity-weighted), routes a few
observations through each with a cost threshold, prints the strong win rate and
the selected endpoint, and traces the cost–quality Pareto curve.

Usage (from ``implementations/routellm/``)::

    python -m routellm_baseline
    python -m routellm_baseline --threshold 0.6 "solve a nonlinear integral"
"""

from __future__ import annotations

import sys

from .data import _HARD, _CHAT, _TIE
from .encoding import HashingEmbedder
from .router import route
from .similarity_weighted import fit_default_sw
from .bert import fit_default_bert
from .matrix_factorization import fit_default_mf
from .threshold import cost_quality_curve
from .types import Candidate, ModelPair


def _candidates():
    return [
        Candidate(name="gpt-4-1106-preview", endpoint="strong-api", cost=1.0),
        Candidate(name="mixtral-8x7b-instruct-v0.1", endpoint="weak-api", cost=0.05),
    ]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    threshold = 0.5
    for token in argv[:]:
        if token.startswith("--threshold="):
            threshold = float(token.split("=", 1)[1])
            argv.remove(token)
        elif token == "--threshold" and len(argv) > argv.index(token) + 1:
            i = argv.index(token)
            threshold = float(argv[i + 1])
            del argv[i : i + 2]
    queries = [a for a in argv if not a.startswith("--")] or _HARD[:2] + _CHAT[:2] + _TIE[:1]

    embedder = HashingEmbedder()
    routers = [
        ("mf", fit_default_mf(embedder)),
        ("bert", fit_default_bert(embedder)),
        ("sw_ranking", fit_default_sw(embedder)),
    ]
    strong, weak = "gpt-4-1106-preview", "mixtral-8x7b-instruct-v0.1"
    candidates = _candidates()
    curve_obs = _HARD[:3] + _CHAT[:3]
    curve_labels = ["strong"] * 3 + ["weak"] * 3

    for name, router in routers:
        print(f"== {name} ==")
        for q in queries:
            decision = route(router, q, candidates, strong=strong, weak=weak, threshold=threshold)
            print(
                f"  {q[:48]:<48} p(strong)={decision.strong_win_rate:+.3f} "
                f"-> {decision.endpoint}"
            )
        win_rates = [router.strong_win_rate(q) for q in curve_obs]
        curve = cost_quality_curve(
            router,
            curve_obs,
            ModelPair(strong=strong, weak=weak),
            candidates,
            win_rates=win_rates,
            labels=curve_labels,
        )
        frontier = ", ".join(
            f"(t={p.threshold:.2f}, c={p.cost:.3f}, q={p.quality:.3f})" for p in curve.frontier
        )
        print(f"  cost-quality frontier: {frontier}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())