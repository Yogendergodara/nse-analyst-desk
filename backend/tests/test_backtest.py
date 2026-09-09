"""Backtest tests (P6). The point of these is to prove the absence of look-ahead."""

from __future__ import annotations


import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.compute import indicators as ind_mod
from alphadesk.data import corporate_actions as ca_mod
from alphadesk.services.backtest import Backtester


@pytest.fixture(scope="module")
def adapter():
    return get_adapter("mock", 30)


def test_adapter_history_never_returns_future_bars(adapter):
    """DI-1 at the source. If this leaks, every backtest below is meaningless."""
    full = adapter.history("RELIANCE", 400)
    cutoff = full.index[len(full) // 2]

    bounded = adapter.history("RELIANCE", 400, as_of=cutoff)
    assert bounded.index.max() <= cutoff
    assert len(bounded) < len(full)


def test_indicators_are_causal(adapter):
    """The indicator value at date T must not change when later bars are added.

    Computed from the same starting bar, so the comparison isolates the only
    thing that matters: whether the future leaks backwards. (Adding EARLIER
    warm-up bars legitimately shifts an EWMA slightly; adding LATER ones must
    not move the value at T at all.)
    """
    full = adapter.history("TCS", 400)
    cutoff = full.index[300]

    with_future = ind_mod.compute_all(full)
    at_cutoff_from_full = with_future.loc[cutoff]

    truncated = ind_mod.compute_all(full[full.index <= cutoff])
    at_cutoff_truncated = truncated.loc[cutoff]

    for column in ("rsi14", "ema200", "macd_hist", "atr14", "adx14", "close"):
        assert at_cutoff_from_full[column] == pytest.approx(
            at_cutoff_truncated[column], abs=1e-9
        ), f"{column} at {cutoff.date()} changed once later bars existed - look-ahead"


def test_backtest_produces_trades_and_a_summary(adapter):
    index = adapter.index_history(400)
    start, end = index.index[220], index.index[-40]

    result = Backtester(adapter, hold_sessions=10, picks_per_rebalance=3).run(
        start, end, step_sessions=20
    )
    summary = result.summary()

    assert result.rebalances > 0
    assert summary["trades"] > 0
    assert 0 <= summary["win_rate"] <= 100
    assert summary["hit_target_pct"] + summary["hit_stop_pct"] <= 100.0


def test_every_trade_is_decided_before_its_outcome_window(adapter):
    """Structural guarantee: a decision date must precede its evaluation bars."""
    index = adapter.index_history(400)
    result = Backtester(adapter, hold_sessions=5, picks_per_rebalance=2).run(
        index.index[220], index.index[-30], step_sessions=25
    )
    assert result.trades

    for trade in result.trades:
        history = adapter.history(trade.symbol, 2000)
        forward = history[history.index > trade.date]
        assert len(forward) >= 1
        assert forward.index.min() > trade.date


def test_entry_price_equals_the_close_available_at_decision_time(adapter):
    """The classic look-ahead: filling at a price that had not printed yet."""
    index = adapter.index_history(400)
    result = Backtester(adapter, hold_sessions=5, picks_per_rebalance=2).run(
        index.index[230], index.index[-30], step_sessions=30
    )
    assert result.trades

    for trade in result.trades[:5]:
        # GAPS B-6: the backtest picks off a corporate-action-adjusted series,
        # so the independent check must adjust too, or a split inside the
        # window makes this assert look like a look-ahead bug when the real
        # difference is a rebased price.
        available, _ = ca_mod.adjusted_history(adapter, trade.symbol, 2000, as_of=trade.date)
        last_close = float(available["close"].iloc[-1])
        # entry is the last visible close, rounded to the nearest NSE tick
        # (0.05, GAPS §9.3) - not paise (0.01) - so it can differ from the raw
        # close by up to half a tick.
        assert trade.entry == pytest.approx(last_close, abs=0.025), (
            "entry must be the last close visible at the decision date"
        )


def test_stops_are_below_entry_and_targets_above_for_every_trade(adapter):
    index = adapter.index_history(400)
    result = Backtester(adapter, hold_sessions=8, picks_per_rebalance=3).run(
        index.index[220], index.index[-30], step_sessions=25
    )
    for trade in result.trades:
        assert trade.stop < trade.entry < trade.target


def test_summary_is_safe_with_no_trades(adapter):
    index = adapter.index_history(400)
    # an empty window: start after end
    result = Backtester(adapter).run(index.index[-1], index.index[-5], step_sessions=5)
    assert result.trades == []
    assert result.summary() == {"trades": 0}


def test_backtest_is_reproducible(adapter):
    index = adapter.index_history(400)
    args = (index.index[230], index.index[-40])
    bt = Backtester(adapter, hold_sessions=8, picks_per_rebalance=3)

    a = bt.run(*args, step_sessions=25).summary()
    b = bt.run(*args, step_sessions=25).summary()
    assert a == b, "a backtest that is not reproducible cannot be trusted"
