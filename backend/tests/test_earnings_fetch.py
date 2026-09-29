"""Earnings are fetched concurrently and off the event loop (NEXT_FIXES S-3).

`cycle.py` called `adapter.earnings(symbol)` in a plain `for` loop inside an async
function: one blocking network call per symbol, in series, on the event loop. Measured
on real data: 44 s for 50 symbols, which was essentially all of `stage2_rank`, and the
whole API stalled while it ran.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import cycle


class _SlowEarnings:
    """Adapter stand-in: each `earnings` call blocks for `delay` seconds."""

    name = "slow"

    def __init__(self, delay=0.05, fail=(), empty=()):
        self.delay, self.fail, self.empty = delay, set(fail), set(empty)
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    def earnings(self, symbol):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(self.delay)
            if symbol in self.fail:
                raise ConnectionError(f"vendor error for {symbol}")
            if symbol in self.empty:
                return {}
            return {"symbol": symbol, "actual": 1.0, "expected": 0.9, "surprise_history": []}
        finally:
            with self._lock:
                self.active -= 1


SYMBOLS = [f"S{i:02d}" for i in range(20)]


def _fetch(adapter, symbols=SYMBOLS):
    return asyncio.run(cycle.fetch_earnings(adapter, symbols))


def test_the_calls_overlap_instead_of_running_one_after_another():
    adapter = _SlowEarnings(delay=0.05)
    started = time.perf_counter()
    reports = _fetch(adapter)
    elapsed = time.perf_counter() - started

    assert len(reports) == len(SYMBOLS)
    serial = 0.05 * len(SYMBOLS)
    assert elapsed < serial * 0.5, f"{elapsed:.2f}s against {serial:.2f}s if serial"
    assert adapter.peak > 1


def test_concurrency_is_bounded_so_a_vendor_is_not_flooded():
    adapter = _SlowEarnings(delay=0.02)
    _fetch(adapter, [f"S{i:03d}" for i in range(60)])
    assert adapter.peak <= cycle.EARNINGS_CONCURRENCY


def test_the_event_loop_keeps_running_while_earnings_are_fetched():
    """Blocking calls on the loop thread froze every other request. A heartbeat
    coroutine must keep ticking through the fetch."""
    adapter = _SlowEarnings(delay=0.05)

    async def scenario():
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        beat = asyncio.create_task(heartbeat())
        await cycle.fetch_earnings(adapter, SYMBOLS)
        beat.cancel()
        return ticks

    assert asyncio.run(scenario()) >= 5


def test_one_failing_symbol_costs_only_that_symbol_and_is_logged(caplog):
    adapter = _SlowEarnings(fail={"S03"})
    with caplog.at_level(logging.WARNING):
        reports = _fetch(adapter)

    assert "S03" not in reports and len(reports) == len(SYMBOLS) - 1
    assert any("S03" in r.message for r in caplog.records)


def test_an_empty_report_is_omitted_not_stored_as_a_measurement():
    """`{}` means the vendor had nothing. It must not become an earnings record."""
    reports = _fetch(_SlowEarnings(empty={"S05"}))
    assert "S05" not in reports


def test_the_result_is_identical_to_the_sequential_answer():
    adapter = _SlowEarnings(delay=0.0)
    sequential = {s: adapter.earnings(s) for s in SYMBOLS}
    assert _fetch(adapter) == sequential


def test_an_adapter_with_no_earnings_feed_yields_nothing():
    class _NoFeed:
        name = "none"

    assert _fetch(_NoFeed()) == {}


def test_the_cycle_stage_is_no_longer_serial_in_the_number_of_symbols():
    """Through the running cycle: with 50 ms per earnings call the ranking stage used
    to cost 50 ms x screened symbols."""
    inner = get_adapter("mock", 60)

    class _Slow:
        def __init__(self):
            self.calls = 0

        def __getattr__(self, name):
            return getattr(inner, name)

        def earnings(self, symbol):
            self.calls += 1
            time.sleep(0.05)
            return inner.earnings(symbol)

    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    slow = _Slow()
    result = asyncio.run(cycle.run_cycle(slow))

    serial_ms = slow.calls * 50
    assert slow.calls >= 10, "the mock should screen enough names for this to mean something"
    assert result.stage_timings_ms["stage2_rank"] < serial_ms * 0.6, (
        f"stage2_rank {result.stage_timings_ms['stage2_rank']:.0f} ms vs {serial_ms} ms serial"
    )
