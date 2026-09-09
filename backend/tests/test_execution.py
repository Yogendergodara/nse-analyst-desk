"""Execution simulation tests (GAPS B-1 … B-9, §9.3).

B-2 is the headline: assuming a stop always fills at the stop removes exactly
the losses that matter, because overnight gaps are when stops fail.
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from alphadesk.services.execution import (
    COST_SCHEDULE_VERSION, FillType, HoldingEvent, RunManifest, SizingConstraints,
    check_holding_events, entry_fill, liquidity_capped_quantity, realism_report,
    resolve_exit, round_to_tick, simulate_partial_fill, size_position,
)


def _bar(open_: float, high: float, low: float, close: float, volume: float = 1e6):
    return pd.Series({"open": open_, "high": high, "low": low, "close": close,
                      "volume": volume})


# ===================================================== B-2 gap through stop


def test_a_gap_through_the_stop_fills_at_the_open_not_the_stop():
    """The sharpest gap in the register. ₹100 → ₹80 through a ₹95 stop is a
    20% loss, not the 5% the stop implies."""
    fill = resolve_exit(_bar(80, 82, 78, 79), stop=95, target=120, bar_index=1)

    assert fill.fill_type == FillType.GAP_THROUGH_STOP
    assert fill.price == 80, "the first tradeable price is the open"
    assert fill.slippage_pct == pytest.approx(15.79, abs=0.1)
    assert "gapped through" in fill.note


def test_an_ordinary_intrabar_stop_fills_at_the_stop():
    fill = resolve_exit(_bar(100, 101, 94, 96), stop=95, target=120, bar_index=1)
    assert fill.fill_type == FillType.STOP
    assert fill.price == 95 and fill.slippage_pct == 0.0


def test_a_bar_spanning_both_levels_is_still_scored_as_a_stop():
    fill = resolve_exit(_bar(100, 125, 90, 118), stop=95, target=120, bar_index=1)
    assert fill.fill_type == FillType.STOP
    assert "order unknown" in fill.note


def test_a_gap_above_the_target_fills_at_the_open_not_the_target():
    """Symmetry matters: the first tradeable price cuts both ways."""
    fill = resolve_exit(_bar(130, 132, 128, 131), stop=95, target=120, bar_index=1)
    assert fill.fill_type == FillType.TARGET
    assert fill.price == 130


def test_an_untouched_bar_produces_no_exit():
    assert resolve_exit(_bar(100, 105, 98, 103), stop=95, target=120, bar_index=1) is None


def test_the_gap_penalty_scales_with_the_size_of_the_gap():
    small = resolve_exit(_bar(94, 95, 93, 94), stop=95, target=120, bar_index=1)
    large = resolve_exit(_bar(60, 62, 58, 59), stop=95, target=120, bar_index=1)
    assert large.slippage_pct > small.slippage_pct * 5


# ============================================================ B-1 entry fills


def test_entry_carries_slippage_and_impact():
    fill = entry_fill(_bar(100, 102, 99, 101), intended=100, quantity=50,
                      slippage_bps=5, impact_cost_pct=0.05)
    assert fill.price > 100, "you do not get the price you decided on"
    assert fill.quantity == 50
    assert fill.slippage_pct == pytest.approx(0.10, abs=0.01)


def test_a_setup_that_gapped_away_is_not_chased():
    """Chasing a gapped entry is how a backtest invents returns."""
    fill = entry_fill(_bar(108, 110, 107, 109), intended=100, quantity=50)
    assert fill.fill_type == FillType.NO_FILL
    assert fill.quantity == 0
    assert "not chased" in fill.note


def test_a_small_gap_still_fills():
    fill = entry_fill(_bar(101, 103, 100, 102), intended=100, quantity=50)
    assert fill.filled


# ================================================ B-3 / B-4 liquidity


def test_an_order_is_capped_at_a_share_of_daily_volume():
    """Backtests that ignore this book huge returns on microcaps that could
    never have been accumulated."""
    quantity, note = liquidity_capped_quantity(100_000, avg_daily_volume=500_000)
    assert quantity == 25_000
    assert "average daily volume" in note


def test_a_small_order_is_not_capped():
    quantity, note = liquidity_capped_quantity(1_000, avg_daily_volume=500_000)
    assert quantity == 1_000 and note is None


def test_a_symbol_with_no_volume_is_untradeable():
    quantity, note = liquidity_capped_quantity(100, avg_daily_volume=0)
    assert quantity == 0 and "untradeable" in note


def test_a_large_order_fills_partially():
    filled, partial = simulate_partial_fill(10_000, bar_volume=100_000)
    assert filled == 5_000 and partial is True


def test_a_modest_order_fills_completely():
    filled, partial = simulate_partial_fill(100, bar_volume=100_000)
    assert filled == 100 and partial is False


# ============================================================== §9.3 sizing


def test_the_basic_risk_budget_still_holds():
    result = size_position(entry=100, stop=95, capital=1_000_000, risk_pct=0.01)
    assert result.tradeable
    assert result.capital_at_risk == pytest.approx(10_000, rel=0.01)


def test_quantity_is_always_a_whole_number_of_lots():
    result = size_position(
        entry=100, stop=95, capital=1_000_000, risk_pct=0.01,
        constraints=SizingConstraints(lot_size=100),
    )
    assert result.quantity % 100 == 0


def test_a_non_aligned_size_is_rounded_down_and_says_so():
    """Rounding UP would quietly exceed the risk budget."""
    result = size_position(
        entry=100, stop=95, capital=1_000_000, risk_pct=0.0037,
        constraints=SizingConstraints(lot_size=100),
    )
    assert result.quantity == 700, "740 shares rounds down to 7 lots, never up to 8"
    assert any("lots" in c for c in result.constraints_applied)
    assert result.capital_at_risk < 1_000_000 * 0.0037


def test_prices_are_rounded_to_the_tick():
    assert round_to_tick(100.123) == 100.1
    assert round_to_tick(100.126) == 100.15
    assert round_to_tick(100.0, tick=0.05) == 100.0

    result = size_position(entry=100.123, stop=95.077, capital=1_000_000, risk_pct=0.01)
    assert result.entry == 100.1 and result.stop == 95.1


def test_the_position_cap_binds_before_the_risk_budget():
    result = size_position(entry=100, stop=99.5, capital=1_000_000, risk_pct=0.01)
    assert result.quantity * result.entry <= 1_000_000 * 0.20 + 1
    assert any("of capital" in c for c in result.constraints_applied)


def test_available_cash_limits_the_order():
    result = size_position(
        entry=100, stop=95, capital=1_000_000, risk_pct=0.01,
        constraints=SizingConstraints(available_cash=50_000),
    )
    assert result.quantity <= 500
    assert any("cash" in c for c in result.constraints_applied)


def test_illiquidity_reduces_the_size():
    result = size_position(entry=100, stop=95, capital=1_000_000, risk_pct=0.01,
                           avg_daily_volume=1_000)
    assert result.quantity <= 50
    assert any("daily volume" in c for c in result.constraints_applied)


def test_an_existing_holding_is_netted_off():
    result = size_position(
        entry=100, stop=95, capital=1_000_000, risk_pct=0.01,
        constraints=SizingConstraints(existing_quantity=1_500),
    )
    assert result.quantity < 2_000
    assert any("existing" in c for c in result.constraints_applied)


def test_a_stop_outside_the_circuit_band_is_flagged():
    """A scrip can lock limit-down without ever trading at the stop."""
    result = size_position(
        entry=100, stop=70, capital=1_000_000, risk_pct=0.01,
        constraints=SizingConstraints(circuit_band_pct=20),
    )
    assert any("circuit band" in c for c in result.constraints_applied)


def test_a_stop_above_entry_is_rejected():
    result = size_position(entry=100, stop=105, capital=1_000_000, risk_pct=0.01)
    assert not result.tradeable
    assert "not below entry" in result.rejected


def test_a_size_below_the_minimum_is_rejected_rather_than_rounded_up():
    result = size_position(
        entry=10_000, stop=9_500, capital=10_000, risk_pct=0.01,
        constraints=SizingConstraints(lot_size=100),
    )
    assert not result.tradeable
    assert "minimum" in result.rejected


# =========================================================== B-7 hold events


def test_a_delisting_during_the_hold_is_detected():
    window = pd.DatetimeIndex([datetime(2026, 3, d) for d in range(1, 11)])
    event = check_holding_events(
        [HoldingEvent("delisted", date(2026, 3, 5), "removed from the exchange")], window
    )
    assert event is not None and event.kind == "delisted"


def test_an_event_after_the_window_is_ignored():
    window = pd.DatetimeIndex([datetime(2026, 3, d) for d in range(1, 5)])
    assert check_holding_events([HoldingEvent("delisted", date(2026, 6, 1))], window) is None


def test_no_events_is_safe():
    window = pd.DatetimeIndex([datetime(2026, 3, 1)])
    assert check_holding_events([], window) is None


# ====================================================== B-8 / B-9 reproducibility


def test_the_manifest_fingerprints_a_run():
    a = RunManifest(seed=42, universe_size=500)
    b = RunManifest(seed=42, universe_size=500)
    assert a.fingerprint() == b.fingerprint()


def test_changing_any_assumption_changes_the_fingerprint():
    base = RunManifest(seed=42, universe_size=500)
    assert RunManifest(seed=43, universe_size=500).fingerprint() != base.fingerprint()
    assert RunManifest(seed=42, universe_size=500,
                       slippage_bps=25).fingerprint() != base.fingerprint()


def test_the_cost_schedule_is_versioned():
    """A result computed under one fee regime is not comparable to another."""
    assert RunManifest(seed=1).cost_schedule == COST_SCHEDULE_VERSION
    assert "2026" in COST_SCHEDULE_VERSION


# ============================================================ realism report


def test_the_realism_report_surfaces_gap_risk():
    fills = [
        resolve_exit(_bar(80, 82, 78, 79), 95, 120, 1),      # gapped
        resolve_exit(_bar(100, 101, 94, 96), 95, 120, 2),    # clean stop
        resolve_exit(_bar(100, 125, 118, 122), 95, 120, 3),  # target
    ]
    report = realism_report([f for f in fills if f])

    assert report["gapped_through_stop"] == 1
    assert report["gap_rate_pct"] == pytest.approx(33.3, abs=0.1)
    assert report["worst_gap_slippage_pct"] > 10
    assert "decorative" in report["note"]


def test_an_empty_report_is_safe():
    assert realism_report([])["fills"] == 0
