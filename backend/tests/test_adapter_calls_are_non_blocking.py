"""Adapter calls must not block the event loop (found investigating a user
report: the intraday chart "takes some time to load").

`/api/stocks/{symbol}/detail`, `/candles` and `/intraday` called the adapter
directly inside `async def` route handlers. For the mock adapter that is
harmless; for the real (yfinance) adapter, every one of those calls is a
genuine blocking network request - so a single slow response froze the whole
process, not just the one request making it. `stock_detail` alone made five
of these sequentially, serialising their latencies on top of that.
"""

from __future__ import annotations

import time

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.domain.types import ScripStatus


@pytest.fixture(scope="module")
def real_history():
    """Genuine, valid OHLCV shape - only the adapter *methods* are slow below,
    not the data itself."""
    return get_adapter("mock", 5).history("TCS", 400)


class _SlowAdapter:
    """Every call sleeps like a real network round-trip would. If these ran
    sequentially and on the event loop thread, `stock_detail` would take
    5 * SLEEP seconds and freeze every other request meanwhile."""

    name = "slow-test"
    SLEEP = 0.15

    def __init__(self, history_df):
        self._history_df = history_df

    def history(self, symbol: str, days: int):
        time.sleep(self.SLEEP)
        return self._history_df

    def last_price(self, symbol: str):
        time.sleep(self.SLEEP)
        return 100.0

    def fundamentals(self, symbol: str):
        time.sleep(self.SLEEP)
        return {}

    def news(self, symbol: str):
        time.sleep(self.SLEEP)
        return []

    def scrip_status(self, symbol: str):
        time.sleep(self.SLEEP)
        return ScripStatus(symbol=symbol)

    def intraday(self, symbol: str, interval: str = "5m", days: int = 5):
        time.sleep(self.SLEEP)
        return self._history_df.tail(75)


async def test_stock_detail_runs_its_five_adapter_calls_concurrently(monkeypatch, real_history):
    import alphadesk.api.app as app_module

    slow = _SlowAdapter(real_history)
    monkeypatch.setattr(app_module, "adapter", slow)

    started = time.perf_counter()
    result = await app_module.stock_detail("TCS")
    elapsed = time.perf_counter() - started

    assert result["symbol"] == "TCS"
    # Five sequential blocking calls would take ~5 * SLEEP; concurrent and
    # off-thread, the whole thing takes about one SLEEP, not five.
    assert elapsed < slow.SLEEP * 2.5, (
        f"took {elapsed:.2f}s - the five adapter calls are not running concurrently"
    )


async def test_stock_price_does_not_block_the_event_loop(monkeypatch, real_history):
    """`/api/stocks/{symbol}/price` backs the portfolio "add a holding" form's
    live auto-fill (a user report: adding a position required looking the
    price up elsewhere first). A blocking call here would freeze the whole
    process on every keystroke that triggers a lookup."""
    import asyncio

    import alphadesk.api.app as app_module

    slow = _SlowAdapter(real_history)
    monkeypatch.setattr(app_module, "adapter", slow)

    ticks = 0

    async def _ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker_task = asyncio.create_task(_ticker())
    try:
        result = await app_module.stock_price("tcs")
    finally:
        ticker_task.cancel()

    assert result == {"symbol": "TCS", "ltp": 100.0}
    assert ticks >= 5, f"only {ticks} ticks progressed - the event loop was blocked"


async def test_stock_price_404s_rather_than_returning_a_made_up_number(monkeypatch, real_history):
    """No price known must read as "not found", never as a fabricated 0 or
    stale figure silently reused."""
    import alphadesk.api.app as app_module
    from fastapi import HTTPException

    class _NoPriceAdapter:
        name = "no-price-test"

        def last_price(self, symbol: str):
            return None

    monkeypatch.setattr(app_module, "adapter", _NoPriceAdapter())

    with pytest.raises(HTTPException) as exc_info:
        await app_module.stock_price("UNKNOWN")
    assert exc_info.value.status_code == 404


async def test_a_slow_adapter_call_does_not_stall_a_concurrent_task(monkeypatch, real_history):
    """The actual bug: while one request waits on a slow adapter call, the
    event loop must still be free to make progress on anything else - another
    request, a WebSocket tick, the quote broadcast loop."""
    import asyncio

    import alphadesk.api.app as app_module

    slow = _SlowAdapter(real_history)
    monkeypatch.setattr(app_module, "adapter", slow)

    ticks = 0

    async def _ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker_task = asyncio.create_task(_ticker())
    try:
        await app_module.intraday_candles("TCS")
    finally:
        ticker_task.cancel()

    # A blocked event loop would have let this run zero or almost zero times
    # during the 0.15s the adapter call took.
    assert ticks >= 5, f"only {ticks} ticks progressed - the event loop was blocked"
