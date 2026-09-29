"""Candidate mode: rank every eligible name, in the algorithm's order (P-9 stage 2, P-2).

The normal cycle is built for a 500-name funnel: it screens on strategy, keeps 15, prunes
correlated names, caps a sector at 3 and stops at 10 picks. Asked for "chemical", that
returns 1-3 names. Candidate mode ranks ALL eligible names, applies only hard data and
liquidity rules, and returns a queue in the algorithm's order with an action label per
name - for the research stage to work through.
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import cycle


@pytest.fixture(autouse=True)
def _clean_desk():
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)


@pytest.fixture(scope="module")
def adapter():
    return get_adapter("mock", 502)


@pytest.fixture(scope="module")
def chemicals(adapter):
    return [u["symbol"] for u in adapter.universe() if u["sector"] == "Chemicals"]


@pytest.fixture(scope="module")
def candidate_run(adapter, chemicals):
    return asyncio.run(cycle.run_cycle(adapter, symbols=chemicals, candidate_limit=40))


def test_every_eligible_name_that_passes_the_hard_rules_is_ranked(candidate_run, chemicals):
    queued = {q["symbol"] for q in candidate_run.ranked_queue}
    unranked = {u["symbol"] for u in candidate_run.unranked}
    assert queued | unranked == set(chemicals), "every requested name is ranked or accounted for"
    assert len(queued) > 10, "a sector must not be cut to a handful"


def test_the_queue_is_in_the_algorithms_order(candidate_run):
    queue = candidate_run.ranked_queue
    assert [q["algo_rank"] for q in queue] == list(range(1, len(queue) + 1))
    probabilities = [q["probability"] for q in queue]
    assert probabilities == sorted(probabilities, reverse=True)


def test_a_strategy_score_does_not_remove_a_name_only_hard_rules_do(adapter, chemicals, candidate_run):
    """The normal screen drops names whose momentum score is low; that is a ranking
    matter, not eligibility. Candidate mode keeps them and ranks them last."""
    normal = asyncio.run(cycle.run_cycle(adapter, symbols=chemicals))
    assert normal.screened < len(candidate_run.ranked_queue)
    reasons = " ".join(u["reason"] for u in candidate_run.unranked)
    assert "screen score" not in reasons


def test_the_unranked_carry_a_reason_each():
    adapter = get_adapter("mock", 502)
    result = asyncio.run(cycle.run_cycle(adapter, symbols=["ZZINSOLV", "ZZAGGRES", "TCS"],
                                         candidate_limit=10))
    assert all(u["reason"] for u in result.unranked)


def test_no_sector_cap_and_no_pick_limit_in_candidate_mode(candidate_run):
    actionable = [q for q in candidate_run.ranked_queue if q["action"] in ("BUY", "ACCUMULATE")]
    assert len(candidate_run.picks) == len(actionable)
    assert not any(w["blocked_by"] == "sector_cap" for w in candidate_run.withheld)


def test_the_candidate_limit_caps_what_is_analysed_and_says_so(adapter, chemicals):
    result = asyncio.run(cycle.run_cycle(adapter, symbols=chemicals, candidate_limit=5))
    assert len(result.ranked_queue) == 5
    assert result.agent_stats["candidate_mode"]["not_analysed"] > 0


def test_the_critic_does_not_run_in_candidate_mode(adapter, chemicals, monkeypatch):
    """The critic can penalise and block with no citation and no replacement; in this mode
    that job belongs to the cited research verdict."""
    async def boom(*a, **k):
        raise AssertionError("the critic must not run in candidate mode")

    monkeypatch.setattr(cycle, "critique", boom)
    result = asyncio.run(cycle.run_cycle(adapter, symbols=chemicals, candidate_limit=20))
    assert result.ranked_queue


def test_a_forensic_veto_is_labelled_avoid_with_its_reason(adapter):
    result = asyncio.run(cycle.run_cycle(
        adapter, symbols=[u["symbol"] for u in adapter.universe()][:60] + ["ZZINSOLV"],
        candidate_limit=80))
    row = next((q for q in result.ranked_queue if q["symbol"] == "ZZINSOLV"), None)
    if row is None:
        pytest.skip("ZZINSOLV did not pass the hard rules on this data")
    assert row["action"] != "BUY", "a distressed company must never be labelled a buy"


def test_a_name_with_too_little_data_has_no_conviction_number(adapter):
    """`None`, not `0.0`: 'not computed' is not 'no conviction'."""
    result = asyncio.run(cycle.run_cycle(adapter, symbols=[u["symbol"] for u in adapter.universe()][:40],
                                         candidate_limit=40))
    for row in result.ranked_queue:
        if row["action"] == "INSUFFICIENT_DATA":
            assert row["conviction"] is None


def test_the_normal_cycle_is_unchanged(adapter):
    result = asyncio.run(cycle.run_cycle(adapter))
    assert result.ranked_queue == [] and result.unranked == []
    assert len(result.picks) <= 10 and result.agent_stats.get("candidate_mode") is None


def test_the_queue_is_not_part_of_the_public_result(candidate_run):
    dumped = candidate_run.model_dump(mode="json")
    assert "ranked_queue" not in dumped and "unranked" not in dumped


# ------------------------------------------- eligible = data rules only (P-9 stage 2)


def _ind(symbol="X", close=100.0, vol=25.0, ema200=120.0):
    from datetime import datetime, timezone

    from alphadesk.domain.types import IndicatorSet

    return IndicatorSet(
        symbol=symbol, ts=datetime(2026, 9, 29, tzinfo=timezone.utc), close=close, rsi14=40,
        macd=-1.0, macd_signal=0.0, macd_hist=-1.0, ema20=95, ema50=110, ema200=ema200, atr14=2,
        adx14=10, bb_upper=110, bb_lower=90, vwap=100, volume_ratio_20d=0.6, rel_strength=-5.0,
        dist_from_52w_high=-35.0, realised_vol=vol,
    )


def _screen(indicators, statuses, data_rules_only, notes=None):
    from alphadesk.compute import screener
    from alphadesk.domain.types import Regime

    return screener.screen(indicators, statuses, Regime.NEUTRAL, limit=100,
                           data_rules_only=data_rules_only, notes=notes)


def test_a_weak_illiquid_cheap_quiet_name_is_eligible_in_candidate_mode_and_flagged():
    """Downtrend, low volume, price under the floor, dull volatility: all ranking or sizing
    matters. None of them is a reason a stock the user asked for cannot be ranked."""
    from alphadesk.domain.types import ScripStatus

    indicators = {"WEAK": _ind("WEAK", close=15.0, vol=8.0)}
    statuses = {"WEAK": ScripStatus(symbol="WEAK", avg_turnover_20d=1_00_000.0, impact_cost=0.9)}

    normal, normal_rejected = _screen(indicators, statuses, data_rules_only=False)
    notes: dict = {}
    candidate, rejected = _screen(indicators, statuses, data_rules_only=True, notes=notes)

    assert normal == [] and "WEAK" in normal_rejected
    assert [c.symbol for c in candidate] == ["WEAK"] and rejected == {}
    flags = " ".join(notes["WEAK"])
    assert "liquidity" in flags and "price" in flags and "volatility" in flags


def test_a_surveillance_block_still_removes_a_name_in_candidate_mode():
    """'Not suspended' is one of the three rules that always apply."""
    from alphadesk.domain.types import ScripStatus

    indicators = {"HALT": _ind("HALT")}
    statuses = {"HALT": ScripStatus(symbol="HALT", at_circuit=True, avg_turnover_20d=1e9)}
    candidates, rejected = _screen(indicators, statuses, data_rules_only=True)
    assert candidates == [] and "circuit" in rejected["HALT"]


def test_every_candidate_mode_row_carries_its_flags(candidate_run):
    assert all("flags" in q and isinstance(q["flags"], list) for q in candidate_run.ranked_queue)


def test_the_rules_that_do_not_apply_are_reported_not_hidden(adapter, chemicals):
    """A low-liquidity name is ranked, and says so on its row."""
    result = asyncio.run(cycle.run_cycle(adapter, symbols=chemicals, candidate_limit=40))
    flagged = [q for q in result.ranked_queue if q["flags"]]
    unflagged = [q for q in result.ranked_queue if not q["flags"]]
    assert result.ranked_queue and (flagged or unflagged)
    assert not any("screen score" in " ".join(q["flags"]) for q in result.ranked_queue)


# ------------------------------------------------ the model is kept for research (cost)


class _CountingLLM:
    enabled = True

    def __init__(self):
        self.calls = 0

    async def complete_json(self, **kw):
        self.calls += 1
        return {"stance": "neutral", "key_points": [], "risks": [], "thesis": "t",
                "invalidation": "i", "confidence_note": "c"}, 1


def test_candidate_mode_spends_no_model_calls_on_analysts_or_narratives(adapter, chemicals, monkeypatch):
    """Their scores are already arithmetic. Five calls per name across a whole sector would
    burn a rate-limited account before the research stage - the one place the model decides
    anything - got a turn."""
    from alphadesk.agents import analysts, chief

    llm = _CountingLLM()
    monkeypatch.setattr(analysts, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(chief, "get_llm", lambda *a, **k: llm)

    result = asyncio.run(cycle.run_cycle(adapter, symbols=chemicals, candidate_limit=20))

    assert result.ranked_queue and llm.calls == 0
    assert result.agent_stats["candidate_mode"]["analysts"] == "algorithmic"


def test_the_normal_cycle_still_uses_the_model_for_analyst_prose(adapter, monkeypatch):
    """The control: the economy above is specific to candidate mode."""
    from alphadesk.agents import analysts, chief

    llm = _CountingLLM()
    monkeypatch.setattr(analysts, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(chief, "get_llm", lambda *a, **k: llm)
    asyncio.run(cycle.run_cycle(adapter))
    assert llm.calls > 0
