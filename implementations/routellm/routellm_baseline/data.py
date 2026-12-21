"""Deterministic offline training data for the learned routers.

Upstream RouteLLM fine-tunes the MF and BERT routers on ``lmsys`` Arena battle
data (downloaded via HuggingFace ``datasets``) plus GPT-4 judge labels, and the
similarity-weighted router embeds the Arena with ``text-embedding-3-small`` — all
paid / networked steps that run once.

For an offline baseline those steps are replaced with a small, fixed, human-written
seed corpus grouped by difficulty. Each row is a :class:`ModelBattle`: a prompt
plus which of two models (``"strong"`` / ``"weak"`` / ``"tie"``) wins it. The
corpus is intentionally easy to separate — hard STEM/reasoning prompts go to the
strong model, chit-chat to the weak model, and a few mixed prompts tie — so the
pure-NumPy learned routers converge above chance and their decision path can be
exercised and tested end to end.
"""

from __future__ import annotations

from dataclasses import dataclass

WINNER_STRONG = "strong"
WINNER_WEAK = "weak"
WINNER_TIE = "tie"


@dataclass
class ModelBattle:
    """One preference-annotated battle: an observation and its winner."""

    prompt: str
    winner: str = WINNER_TIE
    model_a: str = "gpt-4-1106-preview"  # strong candidate
    model_b: str = "mixtral-8x7b-instruct-v0.1"  # weak candidate

    def __post_init__(self) -> None:
        if self.winner not in (WINNER_STRONG, WINNER_WEAK, WINNER_TIE):
            raise ValueError(f"unknown winner {self.winner!r}")
        if not self.prompt:
            raise ValueError("battle prompt must be non-empty")


@dataclass
class ArenaBattle:
    """One Arena-style battle for the similarity-weighted router.

    ``model_a``/``model_b`` are model names and ``winner`` is ``"a"`` / ``"b"`` /
    ``"tie"``, matching the upstream ``preprocess_battles`` output columns.
    """

    prompt: str
    model_a: str
    model_b: str
    winner: str

    def __post_init__(self) -> None:
        if self.winner not in ("a", "b", "tie"):
            raise ValueError(f"unknown winner {self.winner!r}")


_HARD = [
    "prove the fundamental theorem of calculus step by step",
    "solve a system of nonlinear differential equations",
    "derive the matrix cookbook Woodbury identity",
    "compute the Galois group of a quartic polynomial",
    "explain the backpropagation chain rule with Jacobians",
    "design an algorithm for the traveling salesman problem",
    "formally reason about a distributed consensus protocol",
    "derive the Kalman filter update equations",
    "analyze the time complexity of a suffix automaton",
    "prove the pigeonhole principle with induction",
    "explain Lagrangian mechanics on a manifold",
    "solve a constrained convex optimization problem",
]

_CHAT = [
    "how are you doing today",
    "what is your favorite color",
    "tell me a short joke",
    "thanks for the help",
    "good morning to you",
    "what did you have for breakfast",
    "nice meeting you here",
    "can you say hello back",
    "please greet the user warmly",
    "just checking in on you",
    "say something friendly",
    "have a great day ahead",
]

_TIE = [
    "summarize this paragraph for me",
    "rewrite the sentence more clearly",
    "list three synonyms for helpful",
    "explain what a router does briefly",
    "fix the grammar in this sentence",
    "give a short definition of entropy",
]

# Deterministic repetition/rotation: every prompt is duplicated a handful of
# times so the learned classifiers see more than a single pass over the corpus.
_DUPS = 4


def default_battles() -> list[ModelBattle]:
    """The default offline MF/BERT training corpus (stable ordering)."""
    battles: list[ModelBattle] = []
    for _ in range(_DUPS):
        for prompt in _HARD:
            battles.append(ModelBattle(prompt=prompt, winner=WINNER_STRONG))
        for prompt in _CHAT:
            battles.append(ModelBattle(prompt=prompt, winner=WINNER_WEAK))
        for prompt in _TIE:
            battles.append(ModelBattle(prompt=prompt, winner=WINNER_TIE))
    return battles


def default_arena() -> tuple[list[ArenaBattle], list[str]]:
    """A tiny offline Arena: round-robin battles among tiered synthetic models.

    Returns ``(battles, models)`` where ``models`` lists the arena model names by
    descending expected skill, so the similarity-weighted router has a hierarchy
    to tier and Elo-rank offline.
    """
    models = [
        "gpt-4-1106-preview",  # tier 0: strongest
        "claude-2.1",  # tier 1
        "gpt-3.5-turbo-1106",  # tier 1
        "mixtral-8x7b-instruct-v0.1",  # tier 2: weakest
        "vicuna-7b",  # tier 2
    ]
    prompts = _HARD[:8] + _CHAT[:8] + _TIE[:4]

    def outcome(i: int, j: int) -> str:
        # The higher-index model is weaker; a closer gap ties more often.
        gap = abs(i - j)
        if gap == 0:
            return "tie"
        if gap == 1:
            return "a" if i < j else "b"
        return "a" if i < j else "b"

    battles: list[ArenaBattle] = []
    for i, a in enumerate(models):
        for j, b in enumerate(models):
            if i == j:
                continue
            for pi, prompt in enumerate(prompts):
                winner = outcome(i, j)
                if (i + j + pi) % 3 == 0 and abs(i - j) >= 2:
                    winner = "tie"  # occasionally draw even across a wide gap
                battles.append(ArenaBattle(prompt=prompt, model_a=a, model_b=b, winner=winner))
    return battles, models


