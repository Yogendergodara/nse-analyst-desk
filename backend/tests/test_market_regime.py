"""The market regime is a property of the market, not of the query (cycle.run_cycle).

The headline failure: breadth - the share of stocks above their 200-day average, one of the three
regime votes - was counted over the QUERY's own names. A query made of falling stocks turned the
whole market RISK_OFF for that answer, and the same stock was judged under a different regime in a
chemical query than in a mixed one. Breadth is now measured over the whole universe, once per
trading day, and shared by every run.
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.adapters.mock_nse import MockNSEAdapter, get_adapter
from alphadesk.compute import indicators as ind_mod
from alphadesk.data import corporate_actions as ca_mod
from alphadesk.services import cycle


@pytest.fixture(autouse=True)
def _fresh_cache():
    cycle.reset_market_breadth()
    yield
    cycle.reset_market_breadth()


@pytest.fixture(scope="module")
def adapter():
    return get_adapter("mock", 502)


def _above_below(adapter):
    above, below = [], []
    for u in adapter.universe():
        # Adjusted, as the cycle reads it: an unadjusted split would put a stock "below" its average.
        close = ca_mod.adjusted_history(adapter, u["symbol"], 400)[0]["close"]
        if len(close) < 210:
            continue
        (above if close.iloc[-1] > ind_mod.ema(close, 200).iloc[-1] else below).append(u["symbol"])
    return above, below


def _run(adapter, symbols):
    return asyncio.run(cycle.run_cycle(adapter, symbols=symbols, candidate_limit=40))


def test_the_same_stock_is_judged_under_the_same_regime_in_a_sector_query_and_a_mixed_one(adapter):
    universe = adapter.universe()
    chemicals = [u["symbol"] for u in universe if u["sector"] == "Chemicals"]
    shared = chemicals[0]
    mixed = [shared] + [u["symbol"] for u in universe if u["sector"] in ("Banking", "IT")][:30]

    a, b = _run(adapter, chemicals), _run(adapter, mixed)
    assert a.regime == b.regime
    assert a.agent_stats["regime_detail"]["breadth_pct"] == b.agent_stats["regime_detail"]["breadth_pct"]
    assert a.agent_stats["regime_detail"]["breadth_basis"] == b.agent_stats["regime_detail"]["breadth_basis"]


def test_a_query_made_only_of_falling_stocks_does_not_turn_the_market_risk_off(adapter):
    above, below = _above_below(adapter)
    assert len(above) >= 20 and len(below) >= 20, "the mock needs both kinds for this test"
    rising, falling = _run(adapter, above[:25]), _run(adapter, below[:25])
    assert rising.agent_stats["regime_detail"]["breadth_pct"] == falling.agent_stats["regime_detail"]["breadth_pct"]
    assert rising.regime == falling.regime


def test_breadth_is_counted_over_the_whole_universe(adapter):
    above, below = _above_below(adapter)
    expected = 100.0 * len(above) / (len(above) + len(below))
    result = _run(adapter, above[:25])
    assert result.agent_stats["regime_detail"]["breadth_pct"] == pytest.approx(expected, abs=0.05)
    assert result.agent_stats["regime_detail"]["breadth_basis"] == f"{len(above) + len(below)} names, whole universe"


def test_the_main_run_uses_the_same_market_measure(adapter):
    main = asyncio.run(cycle.run_cycle(adapter))
    filtered = _run(adapter, _above_below(adapter)[1][:25])
    assert main.regime == filtered.regime
    assert main.agent_stats["regime_detail"]["breadth_pct"] == filtered.agent_stats["regime_detail"]["breadth_pct"]


class Counting(MockNSEAdapter):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.history_calls = 0

    def history(self, symbol, days=400, as_of=None):
        self.history_calls += 1
        return super().history(symbol, days, as_of)


def test_the_market_is_measured_once_a_day_not_once_a_query():
    feed = Counting(120)
    first = asyncio.run(cycle.market_breadth(feed))
    calls = feed.history_calls
    second = asyncio.run(cycle.market_breadth(feed))
    assert first == second and feed.history_calls == calls


def test_with_no_measurable_name_breadth_is_unknown_not_zero():
    class Empty(MockNSEAdapter):
        def history(self, symbol, days=400, as_of=None):
            return super().history(symbol, days, as_of).iloc[-50:]

    breadth, basis = asyncio.run(cycle.market_breadth(Empty(60)))
    assert breadth is None and basis.startswith("0 names")
