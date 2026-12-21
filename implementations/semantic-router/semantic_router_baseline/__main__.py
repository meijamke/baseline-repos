"""Command-line demo of the semantic-router baseline.

Runs a small refund / shipping / pricing endpoint set through the offline
default encoder and prints the ranked routes plus the selected endpoint.

Usage (from ``implementations/semantic-router/``)::

    python -m semantic_router_baseline "Can I get a refund?"
    python -m semantic_router_baseline --dynamic "track my order"
    python -m semantic_router_baseline --rank "change my plan"
"""

from __future__ import annotations

import sys

from .encoder import HashingEmbedder
from .route import Route
from .router import SemanticRouter


def demo_routes() -> list[Route]:
    return [
        Route(
            name="refund",
            endpoint="refund-service",
            utterances=[
                "I want a refund",
                "give me my money back",
                "my order arrived broken",
                "cancel my order and refund me",
            ],
        ),
        Route(
            name="shipping",
            endpoint="shipping-service",
            utterances=[
                "where is my package",
                "track my order",
                "when will my delivery arrive",
                "my shipment is delayed",
            ],
        ),
        Route(
            name="pricing",
            endpoint="billing-service",
            utterances=[
                "how much does it cost",
                "what are your pricing plans",
                "upgrade my subscription",
                "I want to change my plan",
            ],
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    dynamic = "--dynamic" in argv
    queries = [a for a in argv if not a.startswith("--")]
    if not queries:
        queries = ["Can I get a refund for my broken order?"]

    router = SemanticRouter(
        demo_routes(),
        HashingEmbedder(),
        score_threshold=0.2,
        dynamic_threshold=dynamic,
    )

    for query in queries:
        print(f"query : {query}")
        for name, score in router.rank(query):
            print(f"  {name:<10} {score:+.4f}")
        choice = router.route(query)
        if choice is not None and choice.endpoint is not None:
            print(
                f"  -> endpoint: {choice.endpoint} "
                f"(score={choice.score:+.4f}, threshold={choice.threshold:+.4f})"
            )
        else:
            print("  -> no endpoint matched")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())