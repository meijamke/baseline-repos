"""Tests for the cache-aware cost gate (port of cache_aware.rs tests).

Each case reproduces the exact upstream case list from
``crates/libsy/src/algorithms/util/cache_aware.rs`` lines 270-303.
"""

import pytest

from switchyard.cache_aware import CacheAware, SessionCall, SessionState
from switchyard.costs import Pricing

#: A consistent prompt byte size: every recorded prompt and the routed request
#: use this size, so the byte count cancels out of the calibration ratio.
BYTES = 1000

# (rate, pick_target, prompt, (stayed, returned), hour, output, calls, expected)
CASES = [
    (1.0, "strong", 20_000, (18_700, 18_249), 0, 500, 9, "weak"),
    (1.0, "strong", 20_000, (18_700, 18_250), 0, 500, 9, "strong"),
    (100.0, "strong", 20_000, (18_700, 18_249), 0, 500, 9, "weak"),
    (100.0, "strong", 20_000, (18_700, 18_250), 0, 500, 9, "strong"),
    (0.01, "strong", 20_000, (18_700, 18_249), 0, 500, 9, "strong"),
    (1.0, "strong", 20_000, (18_700, 18_249), 100, 500, 9, "weak"),
    (1.0, "strong", 20_000, (18_700, 18_250), 0, 1000, 9, "weak"),
    (1.0, "strong", 20_000, (18_700, 18_250), 0, None, 9, "weak"),
    (1.0, "strong", 20_000, (20_000, 19_999), 0, None, 9, "weak"),
    (1.0, "strong", 40_000, (18_700, 39_000), 0, 500, 9, "strong"),
    (1.0, "strong", 20_000, (19_000, 2_000), 0, 500, 6, "strong"),
    (1.0, "strong", 20_000, (19_000, 2_000), 0, 500, 10, "strong"),
    (1.0, "weak", 20_000, (2_000, 19_000), 0, 500, 9, "weak"),
]


def make_pricing(rate):
    return Pricing.from_groups(
        [
            {
                "models": ["weak"],
                "input": 1.0,
                "output": 1.0,
                "cache_read": 0.0,
                "cache_write": 1.0,
                "cache_write_1h": 2.0,
            },
            {
                "models": ["strong"],
                "input": rate,
                "output": rate,
                "cache_read": 0.0,
                "cache_write": rate,
            },
        ]
    )


def build_session(prompt, stayed, returned, hour, output, calls):
    stay = ("weak", stayed)
    visit = ("strong", returned)
    history = [
        ("strong", 0),
        ("weak", 0),
        stay,
        visit,
        stay,
        stay,
        visit,
        stay,
        stay,
        ("retired", 0),
    ]
    session = SessionState("s", ["weak", "strong"])
    for target, read in history[:calls]:
        tokens = prompt if target == "strong" else 20_000
        written = hour if target == "weak" else 0
        out = output if target == "strong" else 500
        session.append_call(
            SessionCall(
                served_model=target,
                input_tokens=tokens - read - written,
                output_tokens=out,
                cached_input_tokens=read,
                cache_creation_input_tokens=written,
                cache_creation_1h_input_tokens=written,
                sent_prompt_bytes=BYTES,
                is_success=True,
                agent_id=None,
            )
        )
    return session


@pytest.mark.parametrize("rate,pick_target,prompt,reads,hour,output,calls,expected", CASES)
def test_cost_veto_uses_the_cache_penalty(rate, pick_target, prompt, reads, hour, output, calls, expected):
    stayed, returned = reads
    session = build_session(prompt, stayed, returned, hour, output, calls)
    cache = CacheAware(max_penalty=1.25, pricing=make_pricing(rate))
    decision = cache.revise_pick(
        session,
        agent=None,
        prompt_bytes=BYTES,
        pick_target=pick_target,
        route_targets=["weak", "strong"],
    )
    if decision is None:
        # The check could not run (insufficient history / model outside route);
        # the pick stands.
        assert expected == pick_target
        return
    assert decision.target == expected
    assert decision.blocked == (decision.target == "weak" and pick_target == "strong")


def test_blocked_switch_reports_the_cache_penalty():
    session = build_session(20_000, 18_700, 18_249, 0, 500, 9)
    cache = CacheAware(max_penalty=1.25, pricing=make_pricing(1.0))
    decision = cache.revise_pick(session, None, BYTES, "strong", route_targets=["weak", "strong"])
    assert decision is not None and decision.blocked
    assert decision.stay_usd == pytest.approx(0.001800)
    assert decision.switch_usd == pytest.approx(0.002251)
    assert decision.cache_penalty == pytest.approx(0.002251 / 0.001800, abs=1e-6)
    assert decision.target == "weak"


def test_switch_at_the_exact_limit_is_allowed():
    session = build_session(20_000, 18_700, 18_250, 0, 500, 9)
    cache = CacheAware(max_penalty=1.25, pricing=make_pricing(1.0))
    decision = cache.revise_pick(session, None, BYTES, "strong", route_targets=["weak", "strong"])
    assert decision is not None and not decision.blocked
    assert decision.target == "strong"
    assert decision.switch_usd == pytest.approx(0.002250)
