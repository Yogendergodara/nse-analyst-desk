"""Candle-series corporate-action tests (GAPS D-7, D-8, D-9).

An unadjusted series is the biggest source of false technical signals in Indian
data: a 1:5 split prints as an 80% crash and poisons every indicator computed
across that bar for months.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from alphadesk.compute import indicators as ind_mod
from alphadesk.data.corporate_actions import (
    CorporateActionService, adjust_series, dedupe_actions, detect_unadjusted_action,
)
from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import CorporateAction


def _frame(n: int = 120, price: float = 1000.0, split_at: int | None = None,
           factor: float = 0.5) -> pd.DataFrame:
    """A flat series, optionally with a raw (unadjusted) price break."""
    idx = pd.DatetimeIndex(
        [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(n)],
        name="ts",
    )
    closes = []
    for i in range(n):
        p = price * factor if (split_at is not None and i >= split_at) else price
        closes.append(p)
    close = pd.Series(closes, index=idx)
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
         "volume": [100_000 if (split_at is None or i < split_at) else 200_000
                    for i in range(n)]},
        index=idx,
    )


def _action(kind: str, day: int, num: float = 1, den: float = 1,
            id_: str = "ca-1") -> CorporateAction:
    return CorporateAction(
        id=id_, symbol="TCS",
        ex_date=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=day),
        action_type=kind, ratio_num=num, ratio_den=den,
    )


# ------------------------------------------------------------------ adjustment


def test_bonus_back_adjusts_prices_before_the_ex_date():
    df = _frame(100, price=1000.0, split_at=60, factor=0.5)
    adjusted, audit = adjust_series(df, [_action("bonus", 60, 1, 1)])

    assert audit.changed and audit.bars_adjusted == 60
    # pre-ex bars come down to the post-ex level: the fake crash disappears
    assert adjusted["close"].iloc[59] == pytest.approx(500.0)
    assert adjusted["close"].iloc[60] == pytest.approx(500.0)
    assert adjusted["close"].pct_change().abs().max() < 0.01


def test_split_five_for_one_is_adjusted():
    df = _frame(100, price=2500.0, split_at=50, factor=0.2)
    adjusted, audit = adjust_series(df, [_action("split", 50, 5, 1)])

    assert adjusted["close"].iloc[49] == pytest.approx(500.0)
    assert adjusted["close"].iloc[50] == pytest.approx(500.0)
    assert audit.cumulative_factor == pytest.approx(0.2)


def test_turnover_is_preserved_by_the_volume_adjustment():
    df = _frame(100, price=1000.0, split_at=60, factor=0.5)
    before = float((df["close"] * df["volume"]).iloc[10])
    adjusted, _ = adjust_series(df, [_action("bonus", 60, 1, 1)])
    after = float((adjusted["close"] * adjusted["volume"]).iloc[10])
    assert after == pytest.approx(before, rel=0.01), "adjusting price must not move turnover"


def test_bars_on_and_after_the_ex_date_are_untouched():
    """D-9: the ex-date is the boundary, and it is exclusive."""
    df = _frame(100, price=1000.0, split_at=60, factor=0.5)
    adjusted, _ = adjust_series(df, [_action("bonus", 60, 1, 1)])
    assert adjusted["close"].iloc[60:].eq(500.0).all()


def test_multiple_actions_compound_correctly():
    """A split then a bonus must apply cumulatively to the oldest bars."""
    df = _frame(120, price=1000.0)
    adjusted, audit = adjust_series(
        df, [_action("split", 40, 2, 1, "a"), _action("bonus", 80, 1, 1, "b")]
    )
    # oldest bars see both factors: 0.5 * 0.5
    assert adjusted["close"].iloc[0] == pytest.approx(250.0)
    # between the two ex-dates only the later factor applies
    assert adjusted["close"].iloc[60] == pytest.approx(500.0)
    # after both, untouched
    assert adjusted["close"].iloc[100] == pytest.approx(1000.0)
    assert audit.cumulative_factor == pytest.approx(0.25)


def test_dividend_does_not_adjust_the_series():
    df = _frame(60)
    adjusted, audit = adjust_series(
        df, [CorporateAction(id="d", symbol="TCS",
                             ex_date=datetime(2026, 2, 1, tzinfo=timezone.utc),
                             action_type="dividend", amount=8.0)]
    )
    assert not audit.changed
    pd.testing.assert_frame_equal(adjusted, df)


def test_no_actions_is_a_safe_no_op():
    df = _frame(30)
    adjusted, audit = adjust_series(df, [])
    assert not audit.changed
    pd.testing.assert_frame_equal(adjusted, df)


def test_action_older_than_the_series_changes_nothing():
    df = _frame(30)
    adjusted, audit = adjust_series(df, [_action("bonus", -10, 1, 1)])
    assert audit.bars_adjusted == 0
    pd.testing.assert_frame_equal(adjusted, df)


def test_naive_index_is_handled():
    df = _frame(60)
    df.index = df.index.tz_localize(None)
    adjusted, audit = adjust_series(df, [_action("split", 30, 2, 1)])
    assert audit.changed


# ------------------------------------------------------------------ D-8 dedupe


def test_duplicate_actions_are_collapsed_to_one():
    """Two vendors reporting the same split must not double-adjust."""
    duplicates = [_action("split", 40, 2, 1, "vendor"), _action("split", 40, 2, 1, "filing")]
    assert len(dedupe_actions(duplicates)) == 1


def test_exchange_filing_wins_over_a_data_vendor():
    actions = [_action("split", 40, 2, 1, "vendor"), _action("split", 40, 5, 1, "filing")]
    sources = {"vendor": "data_vendor", "filing": "exchange_filing"}
    winner = dedupe_actions(actions, sources)[0]
    assert winner.id == "filing" and winner.ratio_num == 5


def test_double_adjustment_is_prevented_end_to_end():
    df = _frame(100, price=1000.0, split_at=60, factor=0.5)
    duplicates = [_action("bonus", 60, 1, 1, "a"), _action("bonus", 60, 1, 1, "b")]
    adjusted, _ = adjust_series(df, duplicates)
    assert adjusted["close"].iloc[0] == pytest.approx(500.0), "must not halve twice"


def test_different_actions_on_the_same_day_both_survive():
    actions = [_action("bonus", 40, 1, 1, "a"), _action("dividend", 40, id_="b")]
    assert len(dedupe_actions(actions)) == 2


# ------------------------------------------------------- indicator consequences


def test_unadjusted_split_wrecks_the_indicators_and_adjustment_repairs_them():
    """The reason this module exists, stated as a test."""
    raw = _frame(250, price=1000.0, split_at=200, factor=0.2)

    broken = ind_mod.compute_all(raw)
    repaired = ind_mod.compute_all(adjust_series(raw, [_action("split", 200, 5, 1)])[0])

    # unadjusted: price sits far below a 200-EMA still anchored to pre-split levels
    assert broken["close"].iloc[-1] < broken["ema200"].iloc[-1] * 0.5
    # adjusted: a flat series sits right on its own average
    assert repaired["close"].iloc[-1] == pytest.approx(repaired["ema200"].iloc[-1], rel=0.02)

    # ATR is measured at the split bar, where the damage is: an EWMA has largely
    # decayed 50 bars later, so comparing at the tail understates the problem.
    assert broken["atr14"].iloc[200] > repaired["atr14"].iloc[200] * 10
    assert broken["atr14"].iloc[-1] > repaired["atr14"].iloc[-1]

    # and the fake crash is the thing a screener would actually trip over
    assert broken["close"].pct_change().min() < -0.75
    assert repaired["close"].pct_change().abs().max() < 0.01


# ------------------------------------------------------------------ detection


def test_an_unadjusted_split_is_flagged_with_its_likely_ratio():
    df = _frame(80, price=1000.0, split_at=40, factor=0.2)
    suspects = detect_unadjusted_action(df)
    assert suspects
    assert suspects[0]["likely_action"] == "5:1 split"
    assert suspects[0]["confidence"] == "high"


def test_a_bonus_is_recognised():
    df = _frame(80, price=1000.0, split_at=40, factor=0.5)
    assert detect_unadjusted_action(df)[0]["likely_action"] == "1:1 bonus / 2:1 split"


def test_a_normal_series_raises_no_suspicion():
    assert detect_unadjusted_action(_frame(120)) == []


def test_an_ordinary_bad_day_is_not_flagged():
    df = _frame(60)
    df.iloc[30, df.columns.get_loc("close")] = 920.0     # a 8% fall
    assert detect_unadjusted_action(df) == []


# ------------------------------------------------------------------ service


async def test_service_adjusts_and_persists():
    store = MemoryStore()
    df = _frame(120, price=1000.0, split_at=60, factor=0.5)
    await store.upsert_candles("TCS", "1d", df)

    audit = await CorporateActionService(store).adjust_symbol(
        "TCS", [_action("bonus", 60, 1, 1)]
    )
    assert audit.changed

    stored = await store.get_candles("TCS", "1d", 200)
    assert stored["close"].iloc[0] == pytest.approx(500.0)


async def test_service_audit_finds_unadjusted_symbols():
    store = MemoryStore()
    await store.upsert_candles("TCS", "1d", _frame(100, split_at=50, factor=0.2))
    await store.upsert_candles("INFY", "1d", _frame(100))

    findings = await CorporateActionService(store).audit_universe(["TCS", "INFY"])
    assert [f["symbol"] for f in findings] == ["TCS"]


async def test_service_is_a_no_op_for_an_unknown_symbol():
    audit = await CorporateActionService(MemoryStore()).adjust_symbol("NOPE", [_action("bonus", 5)])
    assert not audit.changed
