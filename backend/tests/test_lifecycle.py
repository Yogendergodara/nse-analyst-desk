"""Symbol lifecycle tests (GAPS D-10 … D-15).

Each failure mode here is silent in production: survivorship bias flatters every
backtest, a rename restarts a 200-EMA, and a delisted holding shows a frozen
price as live P&L.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from alphadesk.data.lifecycle import (
    IndexMembership, ListingStatus, MembershipSpan, MergerEvent, Series, SymbolRecord,
    SymbolResolver, TradabilityService, TradingHalt, apply_merger, filter_session_bars,
    is_muhurat, price_is_executable,
)
from alphadesk.domain.constants import IST
from alphadesk.domain.types import Position


def _record(symbol: str, **kw) -> SymbolRecord:
    base = dict(
        symbol=symbol, isin=f"INE{abs(hash(symbol)) % 10**9:09d}", name=symbol,
        listed_on=date(2015, 1, 1), last_trade_date=date.today(),
        last_traded_price=100.0,
    )
    base.update(kw)
    return SymbolRecord(**base)


# ============================================== D-10 point-in-time membership


def _membership() -> IndexMembership:
    return IndexMembership([
        MembershipSpan("SURVIVOR", "nifty500", date(2015, 1, 1)),
        MembershipSpan("STILLHERE", "nifty500", date(2018, 6, 1)),
        MembershipSpan("DELISTED", "nifty500", date(2015, 1, 1), date(2021, 3, 31)),
        MembershipSpan("DROPPED", "nifty500", date(2016, 1, 1), date(2022, 9, 30)),
        MembershipSpan("NEWCOMER", "nifty500", date(2024, 1, 1)),
    ])


def test_membership_reflects_the_universe_as_it_was():
    m = _membership()
    then = m.members_on("nifty500", date(2020, 6, 1))
    assert set(then) == {"SURVIVOR", "STILLHERE", "DELISTED", "DROPPED"}
    assert "NEWCOMER" not in then, "a 2024 addition cannot be in a 2020 universe"


def test_companies_that_died_are_present_in_the_historical_universe():
    """The entire point: backtests must include names that later failed."""
    m = _membership()
    assert "DELISTED" in m.members_on("nifty500", date(2020, 1, 1))
    assert "DELISTED" not in m.members_on("nifty500", date(2026, 1, 1))


def test_membership_boundaries_are_inclusive():
    m = _membership()
    assert m.was_member("DELISTED", "nifty500", date(2021, 3, 31))
    assert not m.was_member("DELISTED", "nifty500", date(2021, 4, 1))
    assert m.was_member("NEWCOMER", "nifty500", date(2024, 1, 1))
    assert not m.was_member("NEWCOMER", "nifty500", date(2023, 12, 31))


def test_survivorship_bias_is_quantified():
    delta = _membership().survivorship_delta("nifty500", date(2020, 1, 1), date(2026, 1, 1))
    assert set(delta["dropped_since"]) == {"DELISTED", "DROPPED"}
    assert delta["survivorship_bias_pct"] > 0
    assert delta["members_then"] > delta["members_now"] - 2


def test_membership_accepts_a_datetime():
    assert _membership().was_member("SURVIVOR", "nifty500", datetime(2020, 6, 1))


def test_unknown_index_returns_nothing():
    assert _membership().members_on("sensex", date(2020, 1, 1)) == []


# ============================================================ D-11 ISIN continuity


def test_a_rename_is_stitched_through_the_isin():
    """Keying on the ticker splits one company's history in two."""
    isin = "INE123456789"
    resolver = SymbolResolver()
    resolver.add(_record("OLDNAME", isin=isin, listed_on=date(2010, 1, 1),
                         successor_symbol="NEWNAME", status=ListingStatus.MERGED))
    resolver.add(_record("NEWNAME", isin=isin, listed_on=date(2022, 5, 1)))

    assert resolver.canonical("OLDNAME").symbol == "NEWNAME"
    assert resolver.history_chain("OLDNAME") == ["OLDNAME", "NEWNAME"]
    assert resolver.history_chain("NEWNAME") == ["OLDNAME", "NEWNAME"]


def test_a_multi_step_rename_chain_resolves_to_the_end():
    isin = "INE999999999"
    resolver = SymbolResolver()
    resolver.add(_record("A", isin=isin, listed_on=date(2010, 1, 1),
                         successor_symbol="B", status=ListingStatus.MERGED))
    resolver.add(_record("B", isin=isin, listed_on=date(2015, 1, 1),
                         successor_symbol="C", status=ListingStatus.MERGED))
    resolver.add(_record("C", isin=isin, listed_on=date(2020, 1, 1)))
    assert resolver.canonical("A").symbol == "C"


def test_a_successor_cycle_does_not_hang():
    resolver = SymbolResolver()
    resolver.add(_record("X", successor_symbol="Y"))
    resolver.add(_record("Y", successor_symbol="X"))
    assert resolver.canonical("X") is not None      # terminates


def test_unknown_symbol_resolves_to_none():
    assert SymbolResolver().canonical("NOPE") is None
    assert SymbolResolver().history_chain("NOPE") == ["NOPE"]


# ====================================================== D-12 delisting/suspension


@pytest.mark.parametrize(
    "kw,fragment",
    [
        ({"status": ListingStatus.DELISTED, "delisted_on": date(2025, 1, 1)}, "delisted"),
        ({"status": ListingStatus.SUSPENDED, "suspended_from": date(2026, 1, 1)}, "suspended"),
        ({"status": ListingStatus.MERGED, "successor_symbol": "NEWCO"}, "merged"),
        ({"series": Series.BE}, "rolling settlement"),
        ({"series": Series.SM}, "rolling settlement"),
    ],
)
def test_untradeable_states_are_refused_with_a_reason(kw, fragment):
    ok, reason = _record("X", **kw).tradeable
    assert not ok and fragment in reason


def test_an_active_eq_scrip_is_tradeable():
    ok, reason = _record("TCS").tradeable
    assert ok and reason is None


def test_a_stale_price_is_not_treated_as_live():
    """A suspended scrip keeps printing its last price forever."""
    stale = _record("X", last_trade_date=date.today() - timedelta(days=30))
    assert stale.price_is_stale()

    fresh = _record("Y", last_trade_date=date.today())
    assert not fresh.price_is_stale()


def test_a_never_traded_scrip_counts_as_stale():
    assert _record("X", last_trade_date=None).price_is_stale()


def test_delisted_positions_are_frozen_rather_than_valued():
    resolver = SymbolResolver()
    resolver.add(_record("GOOD"))
    resolver.add(_record("DEAD", status=ListingStatus.DELISTED,
                         delisted_on=date(2025, 6, 1)))

    positions = [
        Position(id="1", symbol="GOOD", qty=10, avg_price=100,
                 opened_at=datetime.now(timezone.utc)),
        Position(id="2", symbol="DEAD", qty=10, avg_price=100,
                 opened_at=datetime.now(timezone.utc)),
    ]
    frozen = TradabilityService(resolver).freeze_untradeable(positions)
    assert [f["symbol"] for f in frozen] == ["DEAD"]
    assert "delisted" in frozen[0]["reason"]


# ============================================================ D-14 halts


def test_a_scrip_halt_blocks_trading_for_that_scrip_only():
    resolver = SymbolResolver()
    resolver.add(_record("TCS"))
    resolver.add(_record("INFY"))

    now = datetime(2026, 3, 2, 11, 0)
    service = TradabilityService(resolver, [
        TradingHalt("TCS", now - timedelta(hours=1), now + timedelta(hours=1), "price band")
    ])
    assert not service.check("TCS", now)[0]
    assert service.check("INFY", now)[0]


def test_a_market_wide_halt_blocks_everything():
    resolver = SymbolResolver()
    resolver.add(_record("TCS"))
    now = datetime(2026, 3, 2, 11, 0)
    service = TradabilityService(resolver, [
        TradingHalt(None, now - timedelta(minutes=5), None, "index circuit breaker")
    ])
    ok, reason = service.check("TCS", now)
    assert not ok and "market-wide" in reason


def test_an_expired_halt_no_longer_blocks():
    resolver = SymbolResolver()
    resolver.add(_record("TCS"))
    now = datetime(2026, 3, 2, 15, 0)
    service = TradabilityService(resolver, [
        TradingHalt("TCS", now - timedelta(hours=4), now - timedelta(hours=3), "halt")
    ])
    assert service.check("TCS", now)[0]


def test_an_unknown_symbol_is_never_tradeable():
    ok, reason = TradabilityService(SymbolResolver()).check("NOPE")
    assert not ok and "unknown" in reason


# ============================================================ D-13 mergers


def test_a_merger_converts_a_holding_at_the_exchange_ratio():
    position = Position(id="1", symbol="OLDCO", qty=100, avg_price=250,
                        opened_at=datetime.now(timezone.utc))
    event = MergerEvent("OLDCO", "NEWCO", date(2026, 4, 1), ratio=0.5)
    result = apply_merger(position, event)

    assert result["symbol"] == "NEWCO"
    assert result["qty"] == 50
    assert result["avg_price"] == pytest.approx(500.0)
    # invested value is unchanged - the whole invariant
    assert result["qty"] * result["avg_price"] == pytest.approx(100 * 250)


def test_a_demerger_ratio_above_one_increases_the_count():
    position = Position(id="1", symbol="PARENT", qty=100, avg_price=600,
                        opened_at=datetime.now(timezone.utc))
    result = apply_merger(position, MergerEvent("PARENT", "SPINCO", date(2026, 4, 1),
                                                ratio=2.0, kind="demerger"))
    assert result["qty"] == 200
    assert result["avg_price"] == pytest.approx(300.0)


# ============================================================ D-15 sessions


def test_pre_open_prices_are_marked_non_executable():
    ok, reason = price_is_executable(datetime(2026, 3, 2, 9, 5, tzinfo=IST))
    assert not ok and "indicative" in reason


def test_continuous_session_prices_are_executable():
    ok, _ = price_is_executable(datetime(2026, 3, 2, 11, 0, tzinfo=IST))
    assert ok


def test_closed_market_prices_are_marked_as_last_traded():
    ok, reason = price_is_executable(datetime(2026, 3, 2, 18, 0, tzinfo=IST))
    assert not ok and "last traded" in reason


def test_holiday_is_recognised():
    ok, reason = price_is_executable(datetime(2026, 1, 26, 11, 0, tzinfo=IST))
    assert not ok and "holiday" in reason


def test_muhurat_bars_are_excluded_from_statistics():
    """A one-hour ceremonial session must not feed volatility or liquidity stats."""
    days = [date(2026, 11, 6), date(2026, 11, 8), date(2026, 11, 9)]
    idx = pd.DatetimeIndex([datetime(d.year, d.month, d.day) for d in days])
    df = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=idx)

    assert is_muhurat(date(2026, 11, 8))
    filtered = filter_session_bars(df)
    assert len(filtered) == 2
    assert datetime(2026, 11, 8) not in filtered.index


def test_filtering_can_be_disabled():
    idx = pd.DatetimeIndex([datetime(2026, 11, 8)])
    df = pd.DataFrame({"close": [100.0]}, index=idx)
    assert len(filter_session_bars(df, exclude_muhurat=False)) == 1


def test_filtering_an_empty_frame_is_safe():
    assert filter_session_bars(pd.DataFrame()).empty
