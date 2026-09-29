"""A daily bar is stale in sessions, not minutes (found by S-0 on real data).

`assess_readiness` applied its 30-minute live-tick limit to the cycle's DAILY bars. A
daily bar is stamped at midnight, so from 09:15 IST every name looked 555+ minutes old
and was withheld as INSUFFICIENT_DATA: on real data, during market hours, the Top 10
and every themed query were empty and not marked degraded. The mock hid it.
"""

from __future__ import annotations

from datetime import date, datetime

import pytest

from alphadesk.algo.publication import assess_readiness
from alphadesk.domain.constants import IST, last_completed_session, trading_days_between


def _at(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=IST)


def _ready(bar: date, now: datetime, **kw):
    return assess_readiness(
        symbol="TCS", completeness=1.0, bars_available=400,
        last_bar_ts=datetime(bar.year, bar.month, bar.day, tzinfo=IST),   # a daily bar: midnight
        analyst_coverage=5, market_open=True, now=now, daily_bars=True, **kw,
    )


# Tue 2026-09-29 is a trading day; Mon 09-28 and Fri 09-25 are too.
MID_SESSION = _at(2026, 9, 29, 12, 36)


def test_the_previous_sessions_bar_is_current_during_market_hours():
    """The headline failure: this returned 'latest price is 756 minutes old'."""
    readiness = _ready(date(2026, 9, 28), MID_SESSION)
    assert readiness.publishable, readiness.problems


def test_a_bar_several_sessions_old_is_stale_and_says_so():
    readiness = _ready(date(2026, 9, 23), MID_SESSION)          # 4 sessions behind
    assert not readiness.publishable
    assert any("sessions" in p and "2026-09-23" in p for p in readiness.problems)


def test_the_weekend_does_not_make_fridays_bar_stale_on_monday_morning():
    monday = _at(2026, 9, 28, 10, 0)
    assert _ready(date(2026, 9, 25), monday).publishable


def test_after_the_close_todays_bar_is_expected_but_yesterdays_still_passes():
    evening = _at(2026, 9, 29, 18, 0)
    assert last_completed_session(evening) == date(2026, 9, 29)
    assert _ready(date(2026, 9, 29), evening).publishable
    assert _ready(date(2026, 9, 28), evening).publishable           # vendor EOD lag of one session
    assert not _ready(date(2026, 9, 25), evening).publishable        # two sessions behind


def test_the_last_completed_session_skips_weekends_and_holidays():
    # Fri 2026-10-02 is an NSE holiday (Gandhi Jayanti): Monday 10-05 morning -> Thu 10-01
    assert last_completed_session(_at(2026, 10, 5, 10, 0)) == date(2026, 10, 1)
    assert last_completed_session(_at(2026, 9, 28, 10, 0)) == date(2026, 9, 25)


def test_counting_sessions_between_dates():
    assert trading_days_between(date(2026, 9, 25), date(2026, 9, 29)) == 2   # Mon, Tue
    assert trading_days_between(date(2026, 9, 29), date(2026, 9, 29)) == 0


def test_a_year_with_no_holiday_list_does_not_invent_staleness():
    """The calendar only lists 2026 holidays. A holiday we don't know about must not
    turn a fresh bar into a veto: worst case a missing holiday adds one session."""
    # Tue 2027-01-26 (Republic Day) is not in our list, so it is counted as a session that
    # produced no bar. On Wed 27th the "last completed session" is therefore the 26th.
    now = _at(2027, 1, 27, 12, 0)
    assert _ready(date(2027, 1, 25), now).publishable, "one unknown holiday must be tolerated"


def test_the_intraday_rule_is_unchanged_for_live_ticks():
    """A stale live tick is still stale in minutes; only daily bars use sessions."""
    stale_tick = assess_readiness(
        symbol="TCS", completeness=1.0, bars_available=400,
        last_bar_ts=MID_SESSION.replace(hour=9), analyst_coverage=5,
        market_open=True, now=MID_SESSION,
    )
    assert any("minutes old" in p for p in stale_tick.problems)


def test_the_cycle_does_not_withhold_fresh_daily_bars_during_market_hours(monkeypatch):
    """Through the running cycle, not just the function: bars shaped like a real
    daily feed (midnight stamps, ending on the last completed session)."""
    import asyncio

    import pandas as pd

    from alphadesk.adapters.mock_nse import get_adapter
    from alphadesk.services import cycle

    class _DailyFeed:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def history(self, symbol, bars, as_of=None):
            df = self._inner.history(symbol, bars) if as_of is None else \
                self._inner.history(symbol, bars, as_of=as_of)
            last = pd.Timestamp(last_completed_session(datetime.now(IST)), tz=IST)
            shift = last - df.index[-1].normalize().tz_convert(IST)
            df = df.copy()
            df.index = (df.index.tz_convert(IST).normalize() + shift)
            return df

    monkeypatch.setattr(cycle.lifecycle, "price_is_executable", lambda now: (True, "session"))
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)

    result = asyncio.run(cycle.run_cycle(_DailyFeed(get_adapter("mock", 60))))

    blocked = [w for w in result.withheld if w["blocked_by"] == "data_readiness"]
    assert not blocked, f"fresh daily bars withheld as stale: {blocked[:2]}"
    assert result.picks
