"""Production-vs-backtest parity and future-leakage (GAPS M-7, M-8).

`test_backtest.py` proves indicators are causal. These go further, at the level of
the whole funnel: (M-7) the backtest and the live cycle must compute the same
numbers from the same data, or a strategy validated in one is not the strategy
shipped in the other; (M-8) nothing after the decision date may influence a pick.
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo.training import purged_walk_forward
from alphadesk.services import cycle
from alphadesk.services.backtest import Backtester


@pytest.fixture(scope="module")
def adapter():
    return get_adapter("mock", 40)


@pytest.fixture(autouse=True)
def _clean_desk():
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)


class _AsOf:
    """The market as it stood at `as_of`: nothing later exists. `perturb` rewrites
    every bar strictly after `as_of` (index and stocks) so leakage is detectable."""

    def __init__(self, inner, as_of, perturb=None):
        self._inner, self._as_of, self._perturb = inner, as_of, perturb

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _cut(self, df):
        if self._perturb is None:
            return df[df.index <= self._as_of]
        df = df.copy()
        later = df.index > self._as_of
        df.loc[later, ["open", "high", "low", "close"]] = self._perturb(df.loc[later, ["open", "high", "low", "close"]])
        return df

    def history(self, symbol, bars, as_of=None):
        df = self._inner.history(symbol, bars, as_of=as_of) if as_of is not None else self._inner.history(symbol, bars)
        return self._cut(df)

    def index_history(self, bars):
        return self._cut(self._inner.index_history(bars))


def _as_of(adapter):
    idx = adapter.index_history(2000).index
    return idx[len(idx) - 60]


def _pick_at(adapter_like, as_of):
    picks, panel, closes = Backtester(adapter_like, picks_per_rebalance=5)._pick_at(
        as_of, [u["symbol"] for u in adapter_like.universe()]
    )
    return picks, panel, closes


# ------------------------------------------------------------------ M-8: leakage


def test_rewriting_the_future_changes_no_pick_no_factor_and_no_price_seen(adapter):
    """Wreck every bar after the decision date. If anything the funnel produces
    moves, the future was being read."""
    as_of = _as_of(adapter)
    clean = _pick_at(_AsOf(adapter, as_of), as_of)
    wrecked = _pick_at(
        _AsOf(adapter, as_of, perturb=lambda later: later * 7.0 + 123.0), as_of
    )

    assert clean[0] == wrecked[0], "picks changed when only the future changed"
    assert clean[1] == wrecked[1], "factor panel changed when only the future changed"
    assert clean[2] == wrecked[2]


def test_the_same_check_can_fail_rewriting_the_past_does_change_the_picks(adapter):
    """The control: a leakage test that nothing can move proves nothing."""
    as_of = _as_of(adapter)

    class _WreckedPast(_AsOf):
        def _cut(self, df):
            df = df[df.index <= self._as_of].copy()
            df.iloc[-30:, df.columns.get_indexer(["close"])] *= 1.5
            return df

    clean = _pick_at(_AsOf(adapter, as_of), as_of)
    moved = _pick_at(_WreckedPast(adapter, as_of), as_of)
    assert clean[2] != moved[2]


@pytest.mark.parametrize("n", [60, 137, 400, 1000])
def test_walk_forward_never_trains_on_or_beside_the_test_window(n):
    """Property: every training index precedes every test index with a gap, on any n."""
    for train, test in purged_walk_forward(n):
        assert train.max() < test.min()
        assert test.min() - train.max() > 1, "no embargo between train and test"


# ------------------------------------------------------------------- M-7: parity


def test_live_and_backtest_compute_identical_indicators_from_the_same_market(adapter):
    """The parts both paths can compute at a date must match exactly. Live reads
    400 bars, the backtest 2000: a window-length dependence would show here."""
    from alphadesk.compute import indicators as ind_mod
    from alphadesk.data import corporate_actions as ca_mod

    as_of = _as_of(adapter)
    world = _AsOf(adapter, as_of)
    live = asyncio.run(cycle.run_cycle(world))
    bench_full = world.index_history(2000)["close"]

    checked = 0
    for row in live.decision_audit:
        if row["agent"] != "technical":
            continue
        facts = {f["metric"]: f["value"] for f in row["evidence"]["facts"]}
        df, _ = ca_mod.adjusted_history(world, row["symbol"], 2000, as_of=as_of)
        ind = ind_mod.latest_indicator_set(
            row["symbol"],
            ind_mod.compute_all(df, bench_full.reindex(df.index).ffill().bfill()),
        )
        assert facts["rsi14"] == pytest.approx(ind.rsi14, abs=0.01), row["symbol"]
        assert facts["adx14"] == pytest.approx(ind.adx14, abs=0.01), row["symbol"]
        checked += 1
    assert checked >= 3, "too few symbols compared - the check would be vacuous"


@pytest.mark.xfail(strict=True, reason=(
    "KNOWN DIVERGENCE (TRACKER B8): the live cycle feeds financial-statement inputs into "
    "the factor composite; the backtest has no point-in-time statements. Strict, so the "
    "day this is closed the test flips and must be promoted."))
def test_live_and_backtest_agree_on_the_final_rank_probability(adapter):
    as_of = _as_of(adapter)
    world = _AsOf(adapter, as_of)
    live = asyncio.run(cycle.run_cycle(world))
    _, panel, _ = _pick_at(world, as_of)

    compared = 0
    for row in live.decision_audit:
        if row["agent"] != "technical" or row["symbol"] not in panel["rank_probability"]:
            continue
        facts = {f["metric"]: f["value"] for f in row["evidence"]["facts"]}
        assert facts["ml_probability"] == pytest.approx(
            panel["rank_probability"][row["symbol"]], abs=1e-3
        ), row["symbol"]
        compared += 1
    assert compared


def test_the_backtest_says_when_it_scored_the_past_on_todays_fundamentals(adapter):
    """The mock's `fundamentals()` takes no date, exactly like the real adapter's.
    A result that does not say so reads as cleaner than it is."""
    index = adapter.index_history(400)
    result = Backtester(adapter, hold_sessions=5, picks_per_rebalance=2).run(
        index.index[230], index.index[-30], step_sessions=30
    )
    assert any("CURRENT fundamentals" in w for w in result.warnings)
    assert result.summary()["warnings"] == result.warnings
    assert result.factor_ic()["warnings"] == result.warnings
