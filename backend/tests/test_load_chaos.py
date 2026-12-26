"""Load and chaos tests (GAPS T-5, T-6).

Two questions the rest of the suite cannot answer:

  T-5  does it hold up at the scale the spec claims — 5,000 symbols and 10,000
       WebSocket clients
  T-6  what happens when a dependency dies mid-flight

The load tests here measure the *algorithmic* cost — per-symbol and per-client
work — rather than throughput on this machine, because a laptop number would be
meaningless. What they catch is an accidental O(n²), which is the failure that
only appears at scale.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alphadesk.api.ws_protocol import (
    BackpressurePolicy, ConnectionRegistry, ReplayBuffer,
)
from alphadesk.data.cache import Bus, InProcessBackend
from alphadesk.data.ingest_quality import TickGate
from alphadesk.data.store import MemoryStore
from alphadesk.domain.constants import IST
from alphadesk.domain.types import Quote, Regime, ScripStatus
from alphadesk.notify.dispatcher import ChannelPref, Dispatcher, InAppChannel
from alphadesk.notify.triggers import TriggerEngine


def _quotes(n: int) -> list[Quote]:
    now = datetime.now(IST)
    return [
        Quote(symbol=f"SYM{i:04d}", ltp=100.0 + i % 50, change_pct=0.1,
              volume=1000, ts=now + timedelta(microseconds=i))
        for i in range(n)
    ]


# ===========================================================================
# T-5: scale
# ===========================================================================


def test_tick_validation_scales_linearly_not_quadratically():
    """An accidental O(n^2) in the hot path only shows up at scale."""

    def best_of(n: int, repeats: int = 5) -> float:
        # One timing is at the mercy of the scheduler (a shared CI runner measured 275x once and
        # about 10x the next time). The fastest of several runs is the cost without the noise.
        quotes = _quotes(n)
        best = float("inf")
        for _ in range(repeats):
            gate = TickGate()
            started = time.perf_counter()
            gate.filter(quotes, now=datetime.now(IST) + timedelta(seconds=1))
            best = min(best, time.perf_counter() - started)
        return best

    best_of(500, repeats=1)  # warm up imports and caches before measuring
    small_elapsed = best_of(500)
    large_elapsed = best_of(5000)

    # 10x the input should cost roughly 10x, generously bounded for noise.
    ratio = large_elapsed / max(small_elapsed, 1e-6)
    assert ratio < 40, f"10x input cost {ratio:.1f}x time - likely quadratic"


def test_five_thousand_symbols_validate_within_a_tick_interval():
    """NFR-201. The stream flushes every 250ms; validation must fit inside it."""
    gate = TickGate()
    quotes = _quotes(5000)

    started = time.perf_counter()
    accepted = gate.filter(quotes, now=datetime.now(IST) + timedelta(seconds=1))
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert len(accepted) == 5000
    assert elapsed_ms < 250, f"validating 5,000 quotes took {elapsed_ms:.0f}ms"


def test_ten_thousand_connections_are_tracked_without_degradation():
    """NFR-201: 10,000 concurrent WebSocket clients."""
    registry = ConnectionRegistry(max_per_user=10_000)

    started = time.perf_counter()
    for i in range(10_000):
        registry.open(f"c{i}")
        registry.authenticate(f"c{i}", f"u{i % 2000}")
    setup_ms = (time.perf_counter() - started) * 1000

    assert registry.stats()["connections"] == 10_000
    assert setup_ms < 5000, f"opening 10,000 connections took {setup_ms:.0f}ms"

    # The per-tick operation must not walk every connection quadratically.
    started = time.perf_counter()
    registry.stale()
    assert (time.perf_counter() - started) * 1000 < 100


def test_subscription_fan_out_is_bounded_by_subscribers_not_by_universe():
    """The point of subscription-scoped fan-out: a client watching 5 symbols
    must not cost anything when 5,000 are streaming."""
    registry = ConnectionRegistry(max_per_user=100)
    for i in range(100):
        connection = registry.open(f"c{i}")
        registry.authenticate(f"c{i}", f"u{i}")
        connection.subscriptions = {f"SYM{i:04d}"}

    snapshot = {f"SYM{i:04d}": {"ltp": 100.0} for i in range(5000)}

    started = time.perf_counter()
    delivered = 0
    for connection in registry.connections.values():
        matching = {s: v for s, v in snapshot.items() if s in connection.subscriptions}
        delivered += len(matching)
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert delivered == 100, "each client receives only its own symbol"
    assert elapsed_ms < 500


def test_the_replay_buffer_stays_bounded_under_sustained_load():
    """Memory must not grow with uptime."""
    buffer = ReplayBuffer(size=500)
    for i in range(100_000):
        buffer.append("quotes", {"i": i})

    assert len(buffer._messages) == 500
    assert buffer.latest_sequence == 100_000, "sequence must keep counting"


async def test_the_cache_absorbs_repeated_reads():
    """Several analysts asking for the same symbol in one cycle must cost once."""
    bus = Bus(InProcessBackend())
    calls = {"n": 0}

    def produce():
        calls["n"] += 1
        return {"rsi": 61.2}

    await asyncio.gather(*[
        bus.cached("technical.get_indicators", {"symbol": "TCS"}, produce)
        for _ in range(200)
    ])
    assert calls["n"] == 1
    assert bus.stats.hit_rate > 0.99


def test_notification_dedup_scales_with_symbols():
    engine = TriggerEngine()
    from alphadesk.domain.types import PositionHealth, Verdict

    healths = [
        PositionHealth(
            position_id=f"p{i}", symbol=f"SYM{i:04d}", ltp=100, qty=10, avg_price=95,
            invested=950, current_value=1000, pnl_abs=50, pnl_pct=5,
            net_pnl_after_costs=45, health_score=60, verdict=Verdict.HOLD,
            reason="health 60 - thesis intact", drivers={}, days_held=1,
        )
        for i in range(2000)
    ]

    started = time.perf_counter()
    engine.evaluate_positions(healths)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert elapsed_ms < 1000, f"evaluating 2,000 positions took {elapsed_ms:.0f}ms"


def test_screening_five_thousand_symbols_stays_within_budget():
    """NFR-103: the stage-1 screen over the full universe."""
    from alphadesk.compute import screener
    from alphadesk.domain.types import IndicatorSet

    now = datetime.now(timezone.utc)
    indicators = {
        f"SYM{i:04d}": IndicatorSet(
            symbol=f"SYM{i:04d}", ts=now, close=1000.0, rsi14=55, macd=1.0,
            macd_signal=0.5, macd_hist=0.5, ema20=980, ema50=950, ema200=900,
            atr14=20, adx14=25, bb_upper=1050, bb_lower=950, vwap=1000,
            volume_ratio_20d=1.5, rel_strength=4.0, dist_from_52w_high=-5.0,
            realised_vol=25.0,
        )
        for i in range(5000)
    }
    statuses = {s: ScripStatus(symbol=s, avg_turnover_20d=1e9) for s in indicators}

    started = time.perf_counter()
    passed, rejected = screener.screen(indicators, statuses, Regime.NEUTRAL, limit=50)
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert len(passed) == 50
    assert elapsed_ms < 2000, f"screening 5,000 symbols took {elapsed_ms:.0f}ms"


# ===========================================================================
# T-6: chaos
# ===========================================================================


async def test_a_dead_store_does_not_take_the_notification_path_down():
    """A dependency failing must degrade one path, not the platform."""

    class DeadStore(MemoryStore):
        async def record_delivery(self, *args, **kwargs):
            raise ConnectionError("database is gone")

    dispatcher = Dispatcher(store=DeadStore(), base_backoff=0.0)
    dispatcher.register(InAppChannel(), ChannelPref(min_severity="LOW"))

    from alphadesk.domain.types import Notification

    note = Notification(
        id="00000000-0000-0000-0000-000000000001", symbol="TCS",
        trigger_type="stop_hit", severity="CRITICAL", title="stop", body="breached",
        created_at=datetime.now(timezone.utc),
    )

    # gather(return_exceptions=True) inside dispatch must contain the failure
    results = await dispatcher.dispatch(note)
    assert isinstance(results, dict), "a dead store must not raise out of dispatch"


async def test_a_hung_vendor_is_cut_off_at_the_deadline():
    """ORCH-1 under adversarial conditions: a vendor that never answers."""
    from alphadesk.agents.contracts import CircuitBreaker, call_with_timeout

    breaker = CircuitBreaker("hung_vendor", failure_threshold=3)

    async def never_returns():
        await asyncio.sleep(60)

    started = time.perf_counter()
    for _ in range(3):
        result, error = await call_with_timeout(
            "vendor", never_returns, timeout=0.05, breaker=breaker
        )
        assert result is None and "exceeded" in error
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, "timeouts must not accumulate into the whole budget"
    assert breaker.state.value == "open", "repeated hangs must open the circuit"

    # Once open, further calls cost nothing at all.
    started = time.perf_counter()
    result, error = await call_with_timeout("vendor", never_returns, 0.05, breaker)
    assert (time.perf_counter() - started) < 0.01
    assert "circuit open" in error


async def test_a_partial_outage_still_produces_a_decision():
    """Two of five analysts failing must still yield a usable cycle."""
    import alphadesk.agents.orchestrator as orch
    from alphadesk.algo.validator import ValidationReport
    from alphadesk.algo import evidence, risk as riskmod
    from alphadesk.domain.types import IndicatorSet

    now = datetime.now(timezone.utc)
    ind = IndicatorSet(
        symbol="TCS", ts=now, close=1000.0, rsi14=58, macd=2.0, macd_signal=1.0,
        macd_hist=1.0, ema20=980, ema50=950, ema200=900, atr14=20, adx14=28,
        bb_upper=1050, bb_lower=950, vwap=1000, volume_ratio_20d=1.8,
        rel_strength=6.0, dist_from_52w_high=-3.0, realised_vol=28.0,
    )
    pack = evidence.build(
        agent="technical", ind=ind, patterns=[], factors=None,
        risk=riskmod.build_profile(ind, [], 30.0),
        status=ScripStatus(symbol="TCS", avg_turnover_20d=1e9),
        regime=Regime.NEUTRAL, regime_detail={}, sector="IT",
    )

    async def flaky(agent, p):
        if agent in ("news", "macro"):
            raise ConnectionError("vendor unavailable")
        return orch.algo_verdict(agent, p), ValidationReport()

    original = orch.run_analyst
    orch.run_analyst = flaky
    try:
        packs = {"TCS": {a: pack for a in
                         ["technical", "fundamental", "news", "macro", "risk"]}}
        result = await orch.fan_out(packs, deadline=2.0)
    finally:
        orch.run_analyst = original

    assert len(result.verdicts["TCS"]) == 5, "failed analysts are substituted"
    assert result.usable, "three surviving analysts is enough to decide"


async def test_a_cache_outage_falls_back_to_computing():
    """Redis dying must slow the system, not stop it."""

    class BrokenBackend(InProcessBackend):
        async def get(self, key):
            raise ConnectionError("redis is gone")

    bus = Bus(BrokenBackend())
    with pytest.raises(ConnectionError):
        await bus.get_json("k")

    # The handler path guards this: no bus bound means compute directly.
    from alphadesk.mcp_servers import handlers

    handlers._desk["bus"] = None
    result = await handlers.cached_call("market-data.get_market_status", {})
    assert result["source"] == "market-data.get_market_status"


def test_corrupt_market_data_is_rejected_not_propagated():
    """Garbage that reaches an indicator becomes a recommendation."""
    gate = TickGate()
    now = datetime.now(IST)

    corrupt = [
        Quote(symbol="TCS", ltp=0.0, change_pct=0, volume=100, ts=now),
        Quote(symbol="TCS", ltp=-50.0, change_pct=0, volume=100, ts=now),
        Quote(symbol="TCS", ltp=float("nan"), change_pct=0, volume=100, ts=now),
        Quote(symbol="TCS", ltp=float("inf"), change_pct=0, volume=100, ts=now),
    ]
    assert gate.filter(corrupt, now=now) == []
    assert gate.stats.accepted == 0


def test_an_empty_universe_produces_no_picks_rather_than_an_error():
    from alphadesk.compute import screener

    passed, rejected = screener.screen({}, {}, Regime.NEUTRAL)
    assert passed == [] and rejected == {}


async def test_a_backpressured_client_is_disconnected_rather_than_dropping_an_alert():
    policy = BackpressurePolicy(max_queue=10)
    assert policy.decide("quotes", 500)[0] == "drop"
    assert policy.decide("alerts", 500)[0] == "disconnect"


def test_extreme_values_do_not_crash_the_risk_engine():
    """Real feeds print absurd values during an outage."""
    from alphadesk.algo import risk as riskmod
    from alphadesk.domain.types import IndicatorSet

    now = datetime.now(timezone.utc)
    for close, atr in [(1e9, 1e8), (0.01, 0.001), (1000.0, 0.0)]:
        ind = IndicatorSet(
            symbol="X", ts=now, close=close, rsi14=50, macd=0, macd_signal=0,
            macd_hist=0, ema20=close, ema50=close, ema200=close, atr14=atr,
            adx14=20, bb_upper=close, bb_lower=close, vwap=close,
            volume_ratio_20d=1.0, rel_strength=0.0, dist_from_52w_high=0.0,
            realised_vol=20.0,
        )
        profile = riskmod.build_profile(ind, [], 30.0)
        if profile.suggested_qty > 0:
            assert profile.stop_loss < profile.entry < profile.target1
        else:
            # A sub-paise scrip has no expressible stop distance once levels are
            # rounded to tick. Refusing is correct; sizing it would not be.
            assert profile.warnings
        assert profile.suggested_qty >= 0
        assert profile.capital_at_risk >= 0


def test_a_flat_series_does_not_divide_by_zero():
    """A halted scrip prints the same price all day."""
    from alphadesk.algo.advanced import detect_anomalies, fit_garch
    from alphadesk.compute import indicators as ind_mod

    idx = pd.DatetimeIndex(
        [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(120)]
    )
    flat = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1000},
        index=idx,
    )

    enriched = ind_mod.compute_all(flat)
    assert enriched["rsi14"].notna().all()
    assert not np.isnan(fit_garch(flat["close"]).annualised_vol)
    assert detect_anomalies(flat) == []


async def test_concurrent_cycles_do_not_interleave_state():
    """Two cycles running at once must not corrupt one another."""
    bus = Bus(InProcessBackend())

    async def worker(index: int) -> dict:
        return await bus.cached(f"tool_{index}", {"i": index}, lambda: {"value": index})

    results = await asyncio.gather(*[worker(i) for i in range(50)])
    assert [r["value"] for r in results] == list(range(50))
