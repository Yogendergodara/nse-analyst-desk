"""Short histories: a recent listing is ranked on what exists, never on what is invented (H12).

The 210-bar minimum exists because the 200-day average needs 200 bars. A newly listed company has
fewer, and the honest answer for the 200-day average is `None`, not a number computed from the
bars that exist and labelled as if it were 200 days. What breaks and would matter: a back-filled
average presented as the real one; a `None` treated as 0 or as 'below the 200-day line'; any
consumer crashing on `None`; the relaxed minimum leaking into queries that did not ask for it.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from alphadesk.adapters.mock_nse import MockNSEAdapter, get_adapter
from alphadesk.algo import evidence, factors, ranker
from alphadesk.compute import indicators as ind_mod
from alphadesk.compute import screener
from alphadesk.domain import concepts as C
from alphadesk.domain.types import Regime
from alphadesk.services import cycle
from alphadesk.services import query_router as R

ADAPTER = get_adapter("mock", 502)


def _indicators(symbol="RELIANCE", bars=400):
    frame = ADAPTER.history(symbol, 400).iloc[-bars:]
    return ind_mod.latest_indicator_set(symbol, ind_mod.compute_all(frame))


def test_a_full_history_is_unchanged():
    ind = _indicators(bars=400)
    assert isinstance(ind.ema200, float) and isinstance(ind.dist_from_52w_high, float)


def test_with_under_200_bars_the_200_day_average_and_52_week_high_are_none_not_computed_from_less():
    ind = _indicators(bars=90)
    assert ind.ema200 is None and ind.dist_from_52w_high is None
    assert ind.ema20 > 0 and ind.ema50 > 0 and ind.atr14 > 0 and ind.realised_vol > 0


def test_the_short_history_set_refuses_below_its_minimum():
    frame = ind_mod.compute_all(ADAPTER.history("RELIANCE", 400).iloc[-40:])
    with pytest.raises(ValueError):
        ind_mod.short_history_indicator_set("RELIANCE", frame)
    ok = ind_mod.compute_all(ADAPTER.history("RELIANCE", 400).iloc[-90:])
    assert ind_mod.short_history_indicator_set("RELIANCE", ok).ema200 is None


def test_the_ranker_treats_a_missing_average_as_neutral_not_as_below_the_line():
    """The old code would have compared close > None and crashed; the tempting fix (treat it as 0)
    scores a new listing as 'above its 200-day average' by a mile."""
    short, full = _indicators(bars=90), _indicators(bars=400)
    _, drivers = ranker._technical_score(short, [])
    assert drivers["trend"] == 0.0 and drivers["ema_stack"] == 0.0 and drivers["proximity_high"] == 0.0
    assert ranker._technical_score(full, [])[1]["trend"] in (1.0, -1.0)
    feats = ranker._features("X", short, None, drivers, Regime.NEUTRAL)
    assert feats["close_vs_ema200"] is None and feats["dist_from_52w_high"] is None


def test_the_screener_skips_rules_that_need_the_missing_average():
    ind = _indicators(bars=90)
    from alphadesk.domain.types import ScripStatus

    status = {"S": ScripStatus(symbol="S", avg_turnover_20d=1e9, impact_cost=0.05)}
    notes: dict = {}
    passed, rejected = screener.screen({"S": ind.model_copy(update={"symbol": "S"})}, status,
                                       Regime.NEUTRAL, data_rules_only=True, notes=notes)
    assert "S" not in rejected
    assert all("200-EMA" not in " ".join(c.reasons) for c in passed)
    risk_off, _ = screener.screen({"S": ind.model_copy(update={"symbol": "S"})}, status,
                                  Regime.RISK_OFF, limit=10)
    assert all("below 200-EMA" not in " ".join(c.reasons) for c in risk_off)


def test_evidence_states_no_fact_rather_than_a_made_up_one():
    ind = _indicators(bars=90)
    pack = evidence.build("technical", ind, [], None, None, None, Regime.NEUTRAL, {}, "IT")
    metrics = {f.metric for f in pack.facts}
    assert "close_vs_ema200" not in metrics and "dist_from_52w_high" not in metrics
    assert "ema_stack_aligned" not in metrics and "rsi14" in metrics
    full = evidence.build("technical", _indicators(bars=400), [], None, None, None, Regime.NEUTRAL, {}, "IT")
    assert "close_vs_ema200" in {f.metric for f in full.facts}


def test_the_factor_model_still_scores_a_name_without_a_52_week_high():
    a, b = _indicators("RELIANCE", 400), _indicators("TCS", 90)
    out = factors.compute({"RELIANCE": a, "TCS": b}, {"RELIANCE": "X", "TCS": "X"}, {})
    assert set(out) == {"RELIANCE", "TCS"} and all(np.isfinite(v.composite) for v in out.values())


def test_breadth_counts_only_the_names_that_have_a_200_day_average():
    """A new listing is not 'below its 200-day line': it has none. Counting it as such would read the
    market as weaker every time an IPO joined."""
    above = _indicators("RELIANCE", 400)
    sets = [above.model_copy(update={"close": above.ema200 * 1.1}),
            above.model_copy(update={"close": above.ema200 * 0.9}),
            _indicators("TCS", 90), _indicators("INFY", 90)]
    assert ind_mod.breadth_above_200(sets) == pytest.approx(50.0)
    assert ind_mod.breadth_above_200([_indicators("TCS", 90)]) is None


# ------------------------------------------------------------------ the cycle


class WithNewListing(MockNSEAdapter):
    """The mock, plus one company whose whole history is 90 sessions."""

    NEW = "ZZNEWCO"

    def universe(self):
        rows = super().universe()
        return rows + [{"symbol": self.NEW, "name": "Newly Listed Co", "sector": "IT", "isin": "INE000ZZ0001"}]

    def history(self, symbol, days, as_of=None):
        if symbol == self.NEW:
            return super().history("TCS", 400).iloc[-90:].copy()
        return super().history(symbol, days, as_of)

    def __getattr__(self, name):                       # the fixture borrows TCS's other data
        raise AttributeError(name)

    def fundamentals(self, symbol):
        return super().fundamentals("TCS" if symbol == self.NEW else symbol)

    def financials(self, symbol):
        return super().financials("TCS" if symbol == self.NEW else symbol)


@pytest.fixture
def new_listing_adapter():
    adapter = WithNewListing(80)
    adapter._params[WithNewListing.NEW] = adapter._params["TCS"]
    return adapter


def _pipeline(min_bars):
    C.register(C.Concept("preset.fresh", "preset", profile=None, read_as="fresh",
                         min_history_bars=min_bars))
    try:
        plan = C.QueryPlan("x", (C.ConceptUse("preset.fresh"),))
        return R.route(plan, R.DataAvailability(frozenset({"sector"})))
    finally:
        del C.CATALOGUE["preset.fresh"]


def _symbols(adapter):
    return [u["symbol"] for u in adapter.universe()][:40] + [WithNewListing.NEW]


def test_a_90_session_listing_is_refused_by_default_with_the_reason(new_listing_adapter):
    result = asyncio.run(cycle.run_cycle(new_listing_adapter, symbols=_symbols(new_listing_adapter),
                                         candidate_limit=50))
    assert WithNewListing.NEW not in {q["symbol"] for q in result.ranked_queue}
    reasons = {u["symbol"]: u["reason"] for u in result.unranked}
    assert "90 bars of history, need 210" == reasons[WithNewListing.NEW]


def test_the_same_listing_is_ranked_when_the_query_lowers_the_minimum_and_says_what_is_missing(
        new_listing_adapter):
    """The H12 acceptance: eligible only under the pipeline that asks for it."""
    pipeline = _pipeline(64)
    assert pipeline.min_history_bars == 64
    result = asyncio.run(cycle.run_cycle(new_listing_adapter, symbols=_symbols(new_listing_adapter),
                                         candidate_limit=50, pipeline=pipeline))
    row = next(q for q in result.ranked_queue if q["symbol"] == WithNewListing.NEW)
    assert any("short history" in f and "90" in f for f in row["flags"])
    assert row["action"] in {"BUY", "ACCUMULATE", "WATCH", "AVOID", "INSUFFICIENT_DATA"}


def test_below_the_lowered_minimum_a_listing_is_still_refused(new_listing_adapter):
    pipeline = _pipeline(120)
    result = asyncio.run(cycle.run_cycle(new_listing_adapter, symbols=_symbols(new_listing_adapter),
                                         candidate_limit=50, pipeline=pipeline))
    reasons = {u["symbol"]: u["reason"] for u in result.unranked}
    assert reasons[WithNewListing.NEW] == "90 bars of history, need 120"


def test_lowering_the_minimum_never_lets_in_a_history_too_short_for_any_indicator():
    """A concept cannot ask for fewer bars than the indicators need (63-bar relative strength)."""
    assert _pipeline(10).min_history_bars == ind_mod.SHORT_HISTORY_MIN_BARS


def test_the_data_frame_of_a_short_history_has_no_nan_in_the_fields_the_set_reads():
    frame = ind_mod.compute_all(ADAPTER.history("RELIANCE", 400).iloc[-90:])
    row = frame.iloc[-1]
    for col in ("rsi14", "macd", "ema20", "ema50", "atr14", "adx14", "bb_upper", "vwap",
                "realised_vol", "rel_strength"):
        assert pd.notna(row[col]), col
