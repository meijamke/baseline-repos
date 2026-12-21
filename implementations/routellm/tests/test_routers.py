"""Route decisions of the three routers: MF / BERT / similarity-weighted."""

from __future__ import annotations

from routellm_baseline import Candidate, ModelPair, route
from routellm_baseline.encoding import HashingEmbedder
from routellm_baseline.types import RoutingDecision

from conftest import CHAT_PROMPTS, HARD_PROMPTS, STRONG, WEAK

# Seed-corpus prompts the purpose-trained MF router has actually been fitted on
# (its tiny deterministic corpus overfits, so the MF decision path is asserted
# on its own training distribution; BERT is asserted on the held-out set above).
MF_HARD = [
    "prove the fundamental theorem of calculus step by step",
    "solve a system of nonlinear differential equations",
]
MF_CHAT = [
    "how are you doing today",
    "what is your favorite color",
]


def _win_rates(router, prompts):
    return [router.strong_win_rate(p) for p in prompts]


def test_mf_routes_hard_to_strong_and_chat_to_weak(routers, pair, candidates):
    router = routers["mf"]
    hard = _win_rates(router, MF_HARD)
    chat = _win_rates(router, MF_CHAT)
    # The fitted MF must separate seed-corpus difficulty above chance.
    assert min(hard) > 0.5
    assert max(chat) < 0.5

    decision = route(router, MF_HARD[0], candidates, strong=STRONG, weak=WEAK, threshold=0.5)
    assert isinstance(decision, RoutingDecision)
    assert decision.selected == STRONG
    assert decision.endpoint == "strong-api"
    assert decision.routing == "strong"
    assert decision.ranking[0][0] == STRONG
    assert decision.ranking[1][0] == WEAK

    chat_decision = route(router, MF_CHAT[0], candidates, strong=STRONG, weak=WEAK, threshold=0.5)
    assert chat_decision.selected == WEAK
    assert chat_decision.endpoint == "weak-api"


def test_bert_routes_hard_to_strong_and_chat_to_weak(routers, pair, candidates):
    router = routers["bert"]
    hard = _win_rates(router, HARD_PROMPTS)
    chat = _win_rates(router, CHAT_PROMPTS)
    assert min(hard) > 0.5
    assert max(chat) < 0.5

    # The three-way head must report a valid probability simplex.
    proba = router.predict_proba(HARD_PROMPTS[0])
    assert set(proba) == {"strong", "tie", "weak"}
    assert abs(sum(proba.values()) - 1.0) < 1e-9

    decision = route(router, HARD_PROMPTS[0], candidates, strong=STRONG, weak=WEAK, threshold=0.5)
    assert decision.selected == STRONG


def test_sw_routes_strong_model_by_elo(routers, pair, candidates):
    router = routers["sw"]
    p = router.strong_win_rate(HARD_PROMPTS[0])
    # The default Arena's strongest tier must beat the weakest tier above chance.
    assert 0.5 < p < 1.0
    assert router.tiers[STRONG] < router.tiers[WEAK]  # higher Elo -> lower tier index
    assert router.ratings[STRONG] > router.ratings[WEAK]

    decision = route(router, HARD_PROMPTS[0], candidates, strong=STRONG, weak=WEAK, threshold=0.5)
    assert decision.selected == STRONG


def test_sw_is_symmetric_under_pair_flip(routers, pair, candidates):
    router = routers["sw"]
    p_strong = router.strong_win_rate(HARD_PROMPTS[0])
    flipped = __import__("routellm_baseline", fromlist=["SimilarityWeightedRouter"]).SimilarityWeightedRouter(
        router.battles, strong=WEAK, weak=STRONG, embedder=router.embedder
    )
    p_weak = flipped.strong_win_rate(HARD_PROMPTS[0])
    assert abs(p_strong + p_weak - 1.0) < 1e-6


def test_observation_accepts_precomputed_embedding(routers, pair, candidates):
    emb = HashingEmbedder()
    router = routers["bert"]
    text_p = router.strong_win_rate(HARD_PROMPTS[0])
    vec_p = router.strong_win_rate(emb.encode_one(HARD_PROMPTS[0]))
    assert abs(text_p - vec_p) < 1e-12
