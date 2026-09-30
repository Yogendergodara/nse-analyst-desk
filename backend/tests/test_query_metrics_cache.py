"""The filter-metrics walk: cost, sharing and freshness (NEXT_FIXES S-6).

The first query after a restart used to pay for a walk over the whole universe, twice if two
arrived together, and the result then lived until the process died. What matters: the walk asks for
nothing it already has, concurrent callers share one walk, it expires, and a real feed is warmed
before anyone asks. The mock is instant and is not warmed. Timings on the real feed are in the
tracker; these tests prove the mechanics, not the seconds.
"""

from __future__ import annotations

import asyncio
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import MockNSEAdapter, get_adapter


class Feed:
    """A stand-in for a real feed: records every call, sleeps a little so walks overlap."""

    MARKET_CAP_INR_PER_UNIT = 1.0
    name = "feed"

    def __init__(self, with_market_cap=True, symbols=("AAA", "BBB", "CCC")):
        self.with_market_cap = with_market_cap
        self.symbols = symbols
        self.calls = {"fundamentals": [], "financials": [], "history": []}
        self.order: list[str] = []

    def universe(self):
        return [{"symbol": s, "name": s, "sector": "IT"} for s in self.symbols]

    def fundamentals(self, symbol):
        time.sleep(0.02)
        self.calls["fundamentals"].append(symbol)
        return {"pe": 20.0, **({"market_cap": 1.2e12} if self.with_market_cap else {})}

    def financials(self, symbol):
        self.calls["financials"].append(symbol)
        return {"current": {"market_cap": 1.2e12}}

    def history(self, symbol, days, as_of=None):
        self.calls["history"].append(symbol)
        self.order.append("history")
        return pd.DataFrame()

    def prefetch_history(self, symbols, days):
        self.order.append(f"prefetch:{len(symbols)}:{days}")


@pytest.fixture(autouse=True)
def _clean_state():
    app_module.STATE["query_metrics"] = None
    app_module.STATE["query_metrics_inflight"] = None
    yield
    app_module.STATE["query_metrics"] = None
    app_module.STATE["query_metrics_inflight"] = None


def _use(monkeypatch, feed):
    monkeypatch.setattr(app_module, "adapter", feed)
    return feed.universe()


def test_statements_are_not_fetched_for_a_market_cap_the_feed_already_supplied(monkeypatch):
    """Three statement downloads per name, only to read a number the profile call had already
    returned. That was half of the cold walk."""
    feed = Feed(with_market_cap=True)
    metrics = asyncio.run(app_module._query_metrics(_use(monkeypatch, feed)))
    assert feed.calls["financials"] == []
    assert metrics["AAA"]["market_cap"] == pytest.approx(120000.0)          # rupees -> crore


def test_statements_are_still_the_fallback_when_the_feed_gave_no_market_cap(monkeypatch):
    feed = Feed(with_market_cap=False)
    metrics = asyncio.run(app_module._query_metrics(_use(monkeypatch, feed)))
    assert sorted(feed.calls["financials"]) == ["AAA", "BBB", "CCC"]
    assert metrics["BBB"]["market_cap"] == pytest.approx(120000.0)


def test_history_is_prefetched_once_in_a_batch_before_any_single_fetch(monkeypatch):
    feed = Feed()
    asyncio.run(app_module._query_metrics(_use(monkeypatch, feed)))
    assert feed.order[0] == "prefetch:3:400" and feed.order.count("prefetch:3:400") == 1
    assert "history" in feed.order[1:]


def test_two_callers_that_arrive_together_share_one_walk(monkeypatch):
    feed = Feed()
    universe = _use(monkeypatch, feed)

    async def both():
        return await asyncio.gather(app_module._query_metrics(universe),
                                    app_module._query_metrics(universe))

    a, b = asyncio.run(both())
    assert a is b and sorted(feed.calls["fundamentals"]) == ["AAA", "BBB", "CCC"]


def test_a_caller_that_gives_up_does_not_kill_the_walk_for_the_others(monkeypatch):
    """A request timeout cancels its own await; the shared walk keeps going for the next caller."""
    feed = Feed()
    universe = _use(monkeypatch, feed)

    async def scenario():
        first = asyncio.ensure_future(app_module._query_metrics(universe))
        await asyncio.sleep(0.005)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        return await app_module._query_metrics(universe)

    metrics = asyncio.run(scenario())
    assert set(metrics) == {"AAA", "BBB", "CCC"} and len(feed.calls["fundamentals"]) == 3


def test_the_metrics_expire_instead_of_living_until_the_process_dies(monkeypatch):
    """Market cap and the 6-month return went stale for as long as the server stayed up."""
    feed = Feed()
    universe = _use(monkeypatch, feed)
    now = [1000.0]
    monkeypatch.setattr(app_module, "_metrics_clock", lambda: now[0])

    asyncio.run(app_module._query_metrics(universe))
    now[0] += app_module.QUERY_METRICS_TTL_SECONDS - 1
    asyncio.run(app_module._query_metrics(universe))
    assert len(feed.calls["fundamentals"]) == 3, "still fresh: no second walk"

    now[0] += 2
    asyncio.run(app_module._query_metrics(universe))
    assert len(feed.calls["fundamentals"]) == 6, "expired: walked again"


class Counting(MockNSEAdapter):
    name = "counting"          # anything but 'mock' counts as a real feed

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.fundamentals_calls = 0

    def fundamentals(self, symbol):
        self.fundamentals_calls += 1
        return super().fundamentals(symbol)


def _wait(predicate, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_a_real_feed_is_warmed_at_startup_before_any_request(monkeypatch):
    feed = Counting(60)
    monkeypatch.setattr(app_module, "adapter", feed)
    with TestClient(app_module.app):
        assert _wait(lambda: app_module.STATE.get("query_metrics") is not None), "never warmed"
        assert feed.fundamentals_calls >= len(feed.universe())


def test_the_mock_is_not_warmed_because_it_is_already_instant(monkeypatch):
    monkeypatch.setattr(app_module, "adapter", get_adapter("mock", 60))
    with TestClient(app_module.app):
        time.sleep(0.5)
        assert app_module.STATE.get("query_metrics") is None


def test_a_warm_up_that_fails_does_not_stop_the_server_starting(monkeypatch):
    class Broken(Counting):
        def fundamentals(self, symbol):
            raise RuntimeError("feed down")

    monkeypatch.setattr(app_module, "adapter", Broken(60))
    with TestClient(app_module.app) as client:
        assert client.get("/api/system/status").status_code in (200, 401)


def test_dividend_only_actions_are_not_downloaded_to_adjust_a_price_they_cannot_change(monkeypatch):
    """A dividend's price factor is exactly 1.0, so fetching a name's dividends to 'adjust' its
    6-month return is a network call with no possible effect. An adapter that says so skips it; one
    that does not say still gets asked (a split must never be missed)."""
    from alphadesk.domain.types import CorporateAction

    class Quiet(Feed):
        CORPORATE_ACTIONS_ADJUST_PRICES = False

        def corporate_actions(self, symbol):
            self.calls.setdefault("actions", []).append(symbol)
            return []

    class Default(Feed):
        def corporate_actions(self, symbol):
            self.calls.setdefault("actions", []).append(symbol)
            return [CorporateAction(id="x", symbol=symbol, ex_date=pd.Timestamp("2026-01-01").to_pydatetime(),
                                    action_type="split", ratio_num=2.0)]

    quiet = Quiet()
    asyncio.run(app_module._query_metrics(_use(monkeypatch, quiet)))
    assert "actions" not in quiet.calls

    app_module.STATE["query_metrics"] = None
    default = Default()
    asyncio.run(app_module._query_metrics(_use(monkeypatch, default)))
    assert sorted(default.calls["actions"]) == ["AAA", "BBB", "CCC"]


def test_the_real_yahoo_adapter_declares_that_its_actions_do_not_adjust_prices():
    from alphadesk.adapters.yfinance_nse import YFinanceNSEAdapter
    assert YFinanceNSEAdapter.CORPORATE_ACTIONS_ADJUST_PRICES is False
    assert getattr(MockNSEAdapter, "CORPORATE_ACTIONS_ADJUST_PRICES", True) is True
