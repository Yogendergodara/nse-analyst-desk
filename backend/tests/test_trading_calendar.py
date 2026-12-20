"""The trading calendar fails loudly outside the years it knows (GAPS D-15 follow-up).

The holiday list only covers 2026. From 1 January 2027 every exchange holiday would be
treated as a trading session - silently: the market reported "open" on a holiday, and a
missing bar looked like a stale feed. NSE publishes each year's holidays late in the
previous year, so the list cannot be extended in advance without inventing dates; what
it can do is refuse to pretend.
"""

from __future__ import annotations

from datetime import date, datetime


from alphadesk.algo.publication import assess_readiness
from alphadesk.domain import constants as C
from alphadesk.domain.constants import IST, calendar_covers, calendar_status, market_status


def _at(y, m, d, hh=12, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=IST)


def _daily(bar: date, now: datetime):
    return assess_readiness(
        symbol="TCS", completeness=1.0, bars_available=400,
        last_bar_ts=datetime(bar.year, bar.month, bar.day, tzinfo=IST),
        analyst_coverage=5, market_open=True, now=now, daily_bars=True,
    )


def test_a_covered_year_is_covered_and_an_uncovered_one_is_not():
    assert calendar_covers(date(2026, 6, 1))
    assert not calendar_covers(date(2027, 1, 4))
    assert not calendar_covers(date(2025, 12, 31))


def test_the_market_status_is_unknown_not_open_when_the_calendar_does_not_cover_the_date():
    """Tuesday 2027-01-26 is Republic Day. 'open' would be a confident wrong answer."""
    assert market_status(_at(2027, 1, 26, 11, 0)) == "unknown"
    assert market_status(_at(2026, 9, 29, 11, 0)) == "open"          # covered: unchanged


def test_readiness_refuses_when_the_calendar_cannot_judge_staleness():
    readiness = _daily(date(2027, 1, 25), _at(2027, 1, 27))
    assert not readiness.publishable
    assert any("calendar" in p and "2027" in p for p in readiness.problems)


def test_readiness_is_unaffected_inside_the_covered_years():
    """The null: a covered date must not gain a calendar problem."""
    readiness = _daily(date(2026, 9, 28), _at(2026, 9, 29))
    assert readiness.publishable, readiness.problems


def test_the_calendar_status_says_what_is_covered_and_when_it_runs_out():
    status = calendar_status(_at(2026, 9, 29))
    assert status["covered_years"] == [2026]
    assert status["today_covered"] is True
    assert status["days_until_uncovered"] == (date(2027, 1, 1) - date(2026, 9, 29)).days
    assert status["warning"] is None or "2026" in status["warning"]


def test_the_status_warns_well_before_the_calendar_runs_out():
    status = calendar_status(_at(2026, 12, 5))
    assert status["warning"] and "2027" in status["warning"]


def test_the_status_states_the_outage_once_it_has_happened():
    status = calendar_status(_at(2027, 1, 4))
    assert status["today_covered"] is False
    assert "no holiday data" in status["warning"]


def test_the_cycle_says_the_calendar_is_out_of_date_instead_of_ranking_on_a_guess(monkeypatch):
    import asyncio

    from alphadesk.adapters.mock_nse import get_adapter
    from alphadesk.services import cycle

    monkeypatch.setattr(C, "NSE_HOLIDAYS_BY_YEAR", {})          # today is now uncovered
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)

    result = asyncio.run(cycle.run_cycle(get_adapter("mock", 40)))

    assert not result.picks
    assert result.degraded and "trading calendar" in result.degraded_reason
    assert result.agent_stats["calendar"]["today_covered"] is False


def test_the_status_endpoint_reports_the_calendar():
    from fastapi.testclient import TestClient

    import alphadesk.api.app as app_module
    from alphadesk.adapters.mock_nse import get_adapter

    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app) as client:
        body = client.get("/api/system/status").json()
    assert "calendar" in body and body["calendar"]["covered_years"]


def test_the_mcp_calendar_tool_says_unknown_for_an_uncovered_year_not_no_holidays():
    """The failure: the tool imported the 2026 list by name, so in 2027 it would hand an agent
    2026's dates - or, once a year is missing, an empty list that reads as 'no holidays', making
    Republic Day a session. An uncovered year must say unknown."""
    from alphadesk.mcp_servers.handlers import trading_calendar

    uncovered = trading_calendar(_at(2027, 1, 26, 11, 0))
    assert uncovered["year"] == 2027 and uncovered["holidays"] == "unknown"
    assert uncovered["holidays_known"] is False and uncovered["today_is_trading_day"] == "unknown"
    assert uncovered["calendar"]["today_covered"] is False

    covered = trading_calendar(_at(2026, 9, 29, 11, 0))
    assert covered["holidays"] == sorted(str(d) for d in C.NSE_HOLIDAYS_BY_YEAR[2026])
    assert covered["today_is_trading_day"] is True
