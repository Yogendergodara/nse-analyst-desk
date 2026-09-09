"""Intraday bars — the one thing a daily candle structurally cannot show:
today's session before it closes. Covers both adapters that implement it.
"""

from __future__ import annotations

import pandas as pd

from fastapi.testclient import TestClient

from alphadesk.adapters.mock_nse import get_adapter


def test_mock_intraday_bars_stay_within_the_daily_range():
    """Each synthetic intraday bar is derived from its own day's real
    open/high/low/close - the daily and intraday views must never disagree
    about what a given day actually did."""
    adapter = get_adapter("mock", 30)
    symbol = adapter.universe()[0]["symbol"]
    daily = adapter.history(symbol, 3)

    intraday = adapter.intraday(symbol, interval="5m", days=3)

    assert not intraday.empty
    assert list(intraday.columns) == ["open", "high", "low", "close", "volume"]

    for ts, day in daily.iterrows():
        same_day = intraday[intraday.index.date == ts.date()]
        if same_day.empty:
            continue
        assert same_day["high"].max() <= day["high"] + 1e-6
        assert same_day["low"].min() >= day["low"] - 1e-6
        assert abs(same_day["close"].iloc[-1] - day["close"]) < 1e-6


def test_mock_intraday_bar_count_matches_the_interval():
    """375 minutes in an NSE session (09:15-15:30): 5m bars must give 75."""
    adapter = get_adapter("mock", 30)
    symbol = adapter.universe()[0]["symbol"]

    intraday = adapter.intraday(symbol, interval="5m", days=1)

    assert len(intraday) == 75


def test_intraday_is_deterministic_across_calls():
    """Seeded off the symbol and each day's own date, same as every other
    generator in this adapter - a second call must reproduce the first bar
    for bar, not merely "a plausible-looking" different path."""
    adapter = get_adapter("mock", 30)
    symbol = adapter.universe()[0]["symbol"]

    first = adapter.intraday(symbol, interval="15m", days=2)
    second = adapter.intraday(symbol, interval="15m", days=2)

    pd.testing.assert_frame_equal(first, second)


# ------------------------------------------------------------- the wired route


def test_the_intraday_endpoint_actually_answers():
    """A daily chart never shows today's session in progress - this route,
    and the frontend toggle that calls it, exist so "is this actually live"
    has an answer. Public, same as /candles: market data carries no user
    identity, and this is on the deliberate PUBLIC_ROUTES allowlist
    (test_no_dead_modules.py) precisely so a new route cannot become
    world-readable by someone forgetting an auth dependency."""
    import alphadesk.api.app as app_module

    with TestClient(app_module.app) as client:
        symbol = app_module.adapter.universe()[0]["symbol"]
        resp = client.get(f"/api/stocks/{symbol}/intraday?interval=5m&days=1")

    assert resp.status_code == 200
    body = resp.json()
    assert body["symbol"] == symbol
    assert body["interval"] == "5m"
    assert len(body["candles"]) == 75
    first = body["candles"][0]
    assert set(first) == {"time", "open", "high", "low", "close", "volume"}
