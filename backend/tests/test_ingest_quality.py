"""Feed hygiene tests (GAPS D-16 … D-25).

Every rejection here is a number that would otherwise have looked entirely
normal on its way into an indicator.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from alphadesk.data.ingest_quality import (
    RejectReason, TickGate, apply_bhavcopy_corrections, audit_candles, detect_restatement,
    quality_score, reconcile_with_bhavcopy,
)
from alphadesk.domain.constants import IST
from alphadesk.domain.types import Quote


def _quote(price: float = 100.0, ts: datetime | None = None, symbol: str = "TCS",
           volume: int = 1000) -> Quote:
    return Quote(symbol=symbol, ltp=price, change_pct=0.0, volume=volume,
                 ts=ts or datetime.now(IST))


# ------------------------------------------------------------------ tick gate


def test_a_clean_tick_is_accepted():
    ok, reason = TickGate().accept(_quote())
    assert ok and reason is None


def test_an_exact_duplicate_is_rejected():
    gate = TickGate()
    ts = datetime.now(IST)
    assert gate.accept(_quote(100.0, ts))[0]
    ok, reason = gate.accept(_quote(100.0, ts))
    assert not ok and reason == RejectReason.DUPLICATE


def test_an_out_of_order_tick_is_rejected():
    gate = TickGate()
    now = datetime.now(IST)
    assert gate.accept(_quote(100.0, now))[0]
    ok, reason = gate.accept(_quote(101.0, now - timedelta(seconds=5)))
    assert not ok and reason == RejectReason.OUT_OF_ORDER


def test_a_stale_sequence_number_is_rejected():
    gate = TickGate()
    now = datetime.now(IST)
    assert gate.accept(_quote(100.0, now), sequence=10)[0]
    ok, reason = gate.accept(_quote(101.0, now + timedelta(seconds=1)), sequence=9)
    assert not ok and reason == RejectReason.STALE_SEQUENCE


def test_sequence_numbers_must_strictly_increase():
    gate = TickGate()
    now = datetime.now(IST)
    gate.accept(_quote(100.0, now), sequence=5)
    ok, _ = gate.accept(_quote(101.0, now + timedelta(seconds=1)), sequence=5)
    assert not ok


@pytest.mark.parametrize("price", [0.0, -5.0, float("nan"), float("inf")])
def test_non_positive_or_non_finite_prices_are_rejected(price):
    """An outage prints zeroes. A zero is not a price."""
    ok, reason = TickGate().accept(_quote(price))
    assert not ok and reason == RejectReason.NON_POSITIVE_PRICE


def test_negative_volume_is_rejected():
    ok, reason = TickGate().accept(_quote(volume=-10))
    assert not ok and reason == RejectReason.NEGATIVE_VOLUME


def test_a_move_no_circuit_band_allows_is_rejected():
    """A 60% jump between two ticks is a bad print, not a price."""
    gate = TickGate()
    now = datetime.now(IST)
    assert gate.accept(_quote(100.0, now))[0]
    ok, reason = gate.accept(_quote(160.0, now + timedelta(seconds=1)))
    assert not ok and reason == RejectReason.IMPLAUSIBLE_MOVE


def test_a_move_within_the_band_is_allowed():
    gate = TickGate()
    now = datetime.now(IST)
    gate.accept(_quote(100.0, now))
    assert gate.accept(_quote(108.0, now + timedelta(seconds=1)))[0]


def test_a_timestamp_from_the_future_is_rejected():
    now = datetime.now(IST)
    ok, reason = TickGate().accept(_quote(100.0, now + timedelta(minutes=5)), now=now)
    assert not ok and reason == RejectReason.FUTURE_TIMESTAMP


def test_a_badly_skewed_clock_is_rejected():
    now = datetime.now(IST)
    ok, reason = TickGate().accept(_quote(100.0, now - timedelta(hours=3)), now=now)
    assert not ok and reason == RejectReason.CLOCK_SKEW


def test_symbols_are_tracked_independently():
    gate = TickGate()
    now = datetime.now(IST)
    assert gate.accept(_quote(100.0, now, symbol="TCS"))[0]
    assert gate.accept(_quote(5000.0, now, symbol="INFY"))[0], "no cross-symbol contamination"


def test_filter_returns_only_clean_quotes_and_counts_the_rest():
    gate = TickGate()
    now = datetime.now(IST)
    batch = [
        _quote(100.0, now),
        _quote(0.0, now + timedelta(seconds=1)),                 # bad price
        _quote(101.0, now + timedelta(seconds=2)),
        _quote(101.0, now + timedelta(seconds=2)),               # duplicate
        _quote(500.0, now + timedelta(seconds=3)),               # implausible
    ]
    clean = gate.filter(batch, now=now + timedelta(seconds=4))
    assert len(clean) == 2

    stats = gate.stats.snapshot()
    assert stats["accepted"] == 2
    assert set(stats["rejected"]) == {
        RejectReason.NON_POSITIVE_PRICE, RejectReason.DUPLICATE,
        RejectReason.IMPLAUSIBLE_MOVE,
    }
    assert 0 < stats["reject_rate"] < 1


# ------------------------------------------------------------- candle audit


def _candles(days: int, start: datetime, skip: set[int] | None = None) -> pd.DataFrame:
    from alphadesk.domain.constants import is_trading_day

    rows, idx, i, added = [], [], 0, 0
    while added < days:
        day = start + timedelta(days=i)
        i += 1
        if not is_trading_day(day.date()):
            continue
        added += 1
        if skip and added in skip:
            continue
        idx.append(day)
        rows.append({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
                     "volume": 1000})
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx))


def test_a_complete_series_audits_clean():
    start = datetime(2026, 2, 2)
    df = _candles(20, start)
    audit = audit_candles("TCS", df, start, df.index[-1])
    assert audit.completeness == 1.0
    assert audit.usable and not audit.missing_days


def test_missing_sessions_are_detected():
    start = datetime(2026, 2, 2)
    full = _candles(20, start)
    gapped = _candles(20, start, skip={5, 6, 7})
    audit = audit_candles("TCS", gapped, start, full.index[-1])
    assert len(audit.missing_days) == 3
    assert audit.completeness < 1.0


def test_a_series_below_the_completeness_floor_is_unusable():
    start = datetime(2026, 2, 2)
    full = _candles(40, start)
    gapped = _candles(40, start, skip=set(range(5, 20)))
    assert not audit_candles("TCS", gapped, start, full.index[-1]).usable


@pytest.mark.parametrize(
    "mutate,problem",
    [
        ({"high": 90.0, "low": 95.0}, "high below low"),
        ({"close": 200.0}, "close outside range"),
        ({"open": 50.0}, "open outside range"),
        ({"close": -1.0}, "non-positive price"),
        ({"volume": -5}, "negative volume"),
    ],
)
def test_impossible_bars_are_flagged(mutate, problem):
    start = datetime(2026, 2, 2)
    df = _candles(10, start)
    for key, value in mutate.items():
        df.iloc[5, df.columns.get_loc(key)] = value

    audit = audit_candles("TCS", df, start, df.index[-1])
    assert audit.invalid_bars
    assert any(problem in p for bar in audit.invalid_bars for p in bar["problems"])
    assert not audit.usable


# ------------------------------------------------------------ quality score


def test_a_clean_series_grades_a():
    start = datetime(2026, 2, 2)
    df = _candles(20, start)
    score = quality_score(audit_candles("TCS", df, start, df.index[-1]))
    assert score["grade"] == "A" and score["tradeable"]


def test_a_gappy_series_is_not_tradeable():
    start = datetime(2026, 2, 2)
    full = _candles(40, start)
    gapped = _candles(40, start, skip=set(range(5, 22)))
    score = quality_score(audit_candles("TCS", gapped, start, full.index[-1]))
    assert not score["tradeable"]
    assert score["grade"] in {"C", "F"}


def test_tick_rejections_drag_the_score_down():
    from alphadesk.data.ingest_quality import QualityStats

    start = datetime(2026, 2, 2)
    audit = audit_candles("TCS", _candles(20, start), start, datetime(2026, 3, 2))

    clean = quality_score(audit)
    noisy_stats = QualityStats(accepted=50, rejected={"duplicate": 50})
    noisy = quality_score(audit, noisy_stats)
    assert noisy["score"] < clean["score"]


# --------------------------------------------------- bhavcopy reconciliation


def test_matching_intraday_and_bhavcopy_reconcile():
    intraday = pd.DataFrame(
        {"open": [100.0], "high": [105.0], "low": [99.0], "close": [104.0]}, index=["TCS"]
    )
    official = {"TCS": {"open": 100.0, "high": 105.0, "low": 99.0, "close": 104.0}}
    result = reconcile_with_bhavcopy(intraday, official)[0]
    assert result.matched and not result.material


def test_a_drifted_high_is_caught():
    """A dropped tick moves the high, and nothing else notices."""
    intraday = pd.DataFrame(
        {"open": [100.0], "high": [104.0], "low": [99.0], "close": [104.0]}, index=["TCS"]
    )
    official = {"TCS": {"open": 100.0, "high": 106.0, "low": 99.0, "close": 104.0}}
    result = reconcile_with_bhavcopy(intraday, official)[0]
    assert not result.matched and result.material
    assert result.field_deltas["high"] < 0


def test_a_symbol_absent_from_our_data_is_reported():
    result = reconcile_with_bhavcopy(pd.DataFrame(), {"TCS": {"close": 100.0}})[0]
    assert not result.matched and "missing" in result.field_deltas


def test_corrections_overwrite_the_days_bar():
    idx = pd.DatetimeIndex([datetime(2026, 3, 2), datetime(2026, 3, 3)])
    df = pd.DataFrame({"open": [100.0, 101.0], "high": [104.0, 105.0],
                       "low": [99.0, 100.0], "close": [103.0, 104.0],
                       "volume": [1000, 1100]}, index=idx)

    corrected, count = apply_bhavcopy_corrections(
        df, {"TCS": {"high": 106.0, "close": 105.5}}, datetime(2026, 3, 3)
    )
    assert count == 1
    assert corrected.loc[idx[1], "high"] == 106.0
    assert corrected.loc[idx[0], "high"] == 104.0, "other days untouched"


# ------------------------------------------------------------ restatements


def test_a_material_restatement_is_flagged():
    changes = detect_restatement({"revenue": 1000.0, "pat": 100.0},
                                 {"revenue": 1000.0, "pat": 80.0})
    assert len(changes) == 1
    assert changes[0]["field"] == "pat"
    assert changes[0]["material"]
    assert changes[0]["change_pct"] == pytest.approx(-20.0)


def test_a_rounding_difference_is_not_a_restatement():
    assert detect_restatement({"revenue": 1000.0}, {"revenue": 1000.5}) == []


def test_a_small_revision_is_reported_but_not_material():
    changes = detect_restatement({"pat": 100.0}, {"pat": 95.0})
    assert changes and not changes[0]["material"]


def test_new_and_non_numeric_fields_are_ignored():
    assert detect_restatement({"name": "TCS"}, {"name": "TCS Ltd", "pat": 100.0}) == []
