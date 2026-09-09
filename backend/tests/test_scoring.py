"""Accuracy-loop tests (P6). The path-walk logic is where backtests usually lie."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from alphadesk.services.scoring import (
    PRIOR_HIT_RATE, WeightLearner, brier_score, evaluate_path, shrink, summarise,
)
from alphadesk.data.store import MemoryStore


def _bars(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    """rows = [(low, high, close), ...]"""
    idx = pd.DatetimeIndex(
        [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(len(rows))]
    )
    return pd.DataFrame(
        {"low": [r[0] for r in rows], "high": [r[1] for r in rows],
         "close": [r[2] for r in rows], "open": [r[2] for r in rows],
         "volume": [1000] * len(rows)},
        index=idx,
    )


# ------------------------------------------------------------------ path walk


def test_target_hit_first_is_a_win():
    out = evaluate_path(100, 95, 110, _bars([(99, 102, 101), (100, 111, 110), (108, 112, 109)]))
    assert out.hit_target and not out.hit_stop
    assert out.price == 110
    assert out.bars_used == 2, "must stop walking at the touch, not run to the end"
    assert out.correct


def test_stop_hit_first_is_a_loss_even_if_it_recovers():
    """The single most common way a backtest flatters itself."""
    out = evaluate_path(100, 95, 110, _bars([(94, 101, 96), (96, 112, 111), (110, 115, 114)]))
    assert out.hit_stop and not out.hit_target
    assert out.price == 95
    assert not out.correct, "a trade stopped out is a loss regardless of what happened next"


def test_a_bar_spanning_both_levels_is_scored_as_a_stop():
    """Without intraday data the order is unknown; assume the unfavourable one."""
    out = evaluate_path(100, 95, 110, _bars([(94, 111, 105)]))
    assert out.hit_stop and not out.hit_target


def test_neither_level_touched_uses_the_closing_price():
    out = evaluate_path(100, 95, 110, _bars([(98, 102, 101), (99, 103, 102), (100, 104, 103)]))
    assert not out.hit_target and not out.hit_stop
    assert out.price == 103
    assert out.correct, "up on the close, nothing breached"


def test_returns_are_net_of_transaction_costs():
    """STAT-1 - a thin winner can be a net loss."""
    out = evaluate_path(100, 99.5, 100.2, _bars([(99.9, 100.25, 100.2)]), qty=100)
    assert out.pct_return > 0
    assert out.cost_adjusted_return < out.pct_return
    assert out.cost_adjusted_return < 0, "a 0.2% move cannot survive round-trip costs"


def test_r_multiple_matches_the_risk_taken():
    out = evaluate_path(100, 90, 120, _bars([(95, 121, 120)]))
    assert out.r_multiple == pytest.approx(2.0, abs=0.01)   # +20 gain on 10 risk


def test_empty_forward_window_returns_none():
    assert evaluate_path(100, 95, 110, _bars([])) is None


# ------------------------------------------------------------------ shrinkage


def test_shrinkage_keeps_small_samples_near_the_prior():
    """STAT-2 - 3 wins from 3 is not a 100% hit rate."""
    tiny = shrink(3, 3)
    assert abs(tiny - PRIOR_HIT_RATE) < 0.06, f"3/3 should stay near the prior, got {tiny}"


def test_shrinkage_converges_on_the_observed_rate_with_volume():
    big = shrink(600, 1000)     # observed 0.60
    assert 0.57 < big < 0.60


def test_shrinkage_is_monotonic_in_evidence():
    rates = [shrink(int(n * 0.7), n) for n in (10, 50, 200, 1000)]
    assert rates == sorted(rates), "more evidence for a good agent must raise its estimate"


def test_brier_score_rewards_calibration():
    confident_right = brier_score([(0.9, True)] * 10)
    confident_wrong = brier_score([(0.9, False)] * 10)
    hedged = brier_score([(0.5, True)] * 5 + [(0.5, False)] * 5)
    assert confident_right < hedged < confident_wrong


# ------------------------------------------------------------------ weights


async def test_weight_learner_rewards_the_accurate_agent():
    store = MemoryStore()
    now = datetime.now(timezone.utc)

    # technical is right most of the time, news is wrong most of the time
    for i in range(120):
        technical_right = i % 10 < 7
        store.outcomes[(f"r{i}", "1w")] = {
            "reco_id": f"r{i}", "horizon_bucket": "1w", "checked_at": now,
            "correct": technical_right, "cost_adjusted_return": 2.0 if technical_right else -1.0,
            "benchmark_return": 0.5, "r_multiple": 1.0 if technical_right else -1.0,
            "regime": "risk_on",
            "agent_breakdown": {
                "technical": {"score": 75 if technical_right else 45},
                "news": {"score": 45 if technical_right else 75},
            },
        }

    rows = await WeightLearner(store).recompute()
    by_agent = {r["agent"]: r for r in rows}

    assert by_agent["technical"]["weight"] > by_agent["news"]["weight"]
    assert by_agent["technical"]["hit_rate"] > by_agent["news"]["hit_rate"]
    assert all(0.4 <= r["weight"] <= 2.0 for r in rows), "weights must stay bounded"


async def test_weight_learner_is_a_no_op_without_outcomes():
    assert await WeightLearner(MemoryStore()).recompute() == []


# ------------------------------------------------------------------ reporting


def test_summary_reports_alpha_not_just_return():
    """STAT-5 - beating nothing is not skill."""
    outcomes = [
        {"correct": True, "cost_adjusted_return": 5.0, "benchmark_return": 4.5, "r_multiple": 1.0,
         "hit_target": True, "hit_stop": False},
        {"correct": True, "cost_adjusted_return": 6.0, "benchmark_return": 5.5, "r_multiple": 1.2,
         "hit_target": True, "hit_stop": False},
    ]
    s = summarise(outcomes)
    assert s["win_rate"] == 100.0
    assert s["avg_alpha"] == pytest.approx(0.5, abs=0.01), "most of the gain was just the market"


def test_summary_computes_drawdown():
    outcomes = [
        {"correct": True, "cost_adjusted_return": 10.0, "benchmark_return": 0, "r_multiple": 2},
        {"correct": False, "cost_adjusted_return": -20.0, "benchmark_return": 0, "r_multiple": -1},
        {"correct": True, "cost_adjusted_return": 5.0, "benchmark_return": 0, "r_multiple": 1},
    ]
    s = summarise(outcomes)
    assert s["max_drawdown_pct"] < -15
    assert s["n"] == 3


def test_empty_summary_is_safe():
    assert summarise([]) == {"n": 0}
