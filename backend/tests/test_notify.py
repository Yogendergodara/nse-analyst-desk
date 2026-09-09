"""Notification tests (P5): triggers, dedup, quiet hours, delivery, retries."""

from __future__ import annotations

from datetime import datetime, time, timezone


from alphadesk.data.store import MemoryStore
from alphadesk.domain.constants import IST
from alphadesk.domain.types import Notification, PositionHealth, Verdict
from alphadesk.notify.dispatcher import ChannelPref, Dispatcher, InAppChannel
from alphadesk.notify.triggers import TriggerEngine


def _health(symbol: str, verdict: Verdict, reason: str, health: float = 50.0) -> PositionHealth:
    return PositionHealth(
        position_id=f"p-{symbol}", symbol=symbol, ltp=100, qty=10, avg_price=95, invested=950,
        current_value=1000, pnl_abs=50, pnl_pct=5.26, net_pnl_after_costs=45,
        health_score=health, verdict=verdict, reason=reason, drivers={}, days_held=2,
    )


def _note(severity: str = "HIGH", id_: str = "55555555-5555-5555-5555-555555555555"):
    return Notification(
        id=id_, symbol="TCS", trigger_type="verdict_change", severity=severity,
        title="t", body="b", created_at=datetime.now(timezone.utc),
    )


# ------------------------------------------------------------------ triggers


def test_fires_once_per_state_transition_not_per_tick():
    """FR-927 - the property that makes alerts usable rather than noise."""
    engine = TriggerEngine()
    h = [_health("TCS", Verdict.TRIM, "health 42 deteriorating")]

    assert len(engine.evaluate_positions(h)) == 1
    assert len(engine.evaluate_positions(h)) == 0      # same state, silent
    assert len(engine.evaluate_positions(h)) == 0
    assert len(engine.suppressed) == 2
    assert all(s["reason"] == "no state transition" for s in engine.suppressed)


def test_escalation_still_notifies():
    engine = TriggerEngine()
    engine.evaluate_positions([_health("TCS", Verdict.TRIM, "health 42 deteriorating")])
    out = engine.evaluate_positions([_health("TCS", Verdict.EXIT, "health 30 below exit threshold")])
    assert len(out) == 1 and out[0].severity == "HIGH"


def test_stop_hit_is_critical():
    engine = TriggerEngine()
    out = engine.evaluate_positions([_health("TCS", Verdict.EXIT, "stop-loss breached at 95.00")])
    assert out[0].severity == "CRITICAL"
    assert out[0].trigger_type == "stop_hit"


def test_critical_bypasses_the_hourly_rate_limit():
    engine = TriggerEngine()
    # saturate the limiter with non-critical traffic
    for i in range(25):
        engine.evaluate_positions([_health(f"SYM{i}", Verdict.TRIM, f"health {40 + i} deteriorating")])
    assert any(s["reason"].startswith("hourly rate limit") for s in engine.suppressed)

    out = engine.evaluate_positions([_health("BIG", Verdict.EXIT, "stop-loss breached at 10.00")])
    assert len(out) == 1, "a CRITICAL alert must never be rate-limited away"


def test_regime_flip_notifies_only_on_change():
    engine = TriggerEngine()
    assert len(engine.evaluate_regime("risk_on")) == 1
    assert len(engine.evaluate_regime("risk_on")) == 0
    assert len(engine.evaluate_regime("risk_off")) == 1


# ------------------------------------------------------------------ dispatch


async def test_delivery_is_recorded_per_channel():
    store = MemoryStore()
    d = Dispatcher(store=store)
    d.register(InAppChannel(), ChannelPref(min_severity="LOW"))

    note = _note()
    await store.save_notification(note, "k", "s")
    result = await d.dispatch(note)

    assert result["in_app"] == "delivered"
    rows = await store.get_deliveries(note.id)
    assert {r["status"] for r in rows} == {"queued", "delivered"}


async def test_a_failing_channel_does_not_block_the_others():
    """NFR-306 - per-channel independence."""

    class Broken:
        name = "broken"

        async def send(self, note):
            raise RuntimeError("smtp down")

    store = MemoryStore()
    d = Dispatcher(store=store, base_backoff=0.0)
    d.register(InAppChannel(), ChannelPref(min_severity="LOW"))
    d.register(Broken(), ChannelPref(min_severity="LOW"))

    note = _note()
    await store.save_notification(note, "k", "s")
    result = await d.dispatch(note)

    assert result["in_app"] == "delivered"
    assert result["broken"] == "failed"


async def test_critical_retries_then_dead_letters():
    """NFR-305 - a CRITICAL alert is never silently lost."""
    attempts = {"n": 0}

    class Flaky:
        name = "flaky"

        async def send(self, note):
            attempts["n"] += 1
            raise RuntimeError("boom")

    store = MemoryStore()
    d = Dispatcher(store=store, base_backoff=0.0, max_attempts=3)
    d.register(Flaky(), ChannelPref(min_severity="LOW"))

    note = _note(severity="CRITICAL")
    await store.save_notification(note, "k", "s")
    await d.dispatch(note)

    assert attempts["n"] == 3
    assert len(d.dead_letter) == 1
    assert d.dead_letter[0]["notification_id"] == note.id


async def test_severity_floor_suppresses_with_a_reason():
    store = MemoryStore()
    d = Dispatcher(store=store)
    d.register(InAppChannel(), ChannelPref(min_severity="HIGH"))

    note = _note(severity="MEDIUM")
    await store.save_notification(note, "k", "s")
    assert (await d.dispatch(note))["in_app"] == "suppressed"

    rows = await store.get_deliveries(note.id)
    assert rows[0]["suppressed_reason"] == "below HIGH severity floor"


async def test_quiet_hours_hold_medium_but_never_critical():
    """FR-924 - and the exemption that makes quiet hours safe."""
    store = MemoryStore()
    d = Dispatcher(store=store)
    d.register(
        InAppChannel(),
        ChannelPref(min_severity="LOW", quiet_start=time(22, 0), quiet_end=time(8, 0)),
    )
    midnight = datetime(2026, 3, 2, 23, 30, tzinfo=IST)

    medium = _note(severity="MEDIUM", id_="66666666-6666-6666-6666-666666666666")
    await store.save_notification(medium, "k", "s")
    assert (await d.dispatch(medium, now_ist=midnight))["in_app"] == "suppressed"

    critical = _note(severity="CRITICAL", id_="77777777-7777-7777-7777-777777777777")
    await store.save_notification(critical, "k2", "s2")
    assert (await d.dispatch(critical, now_ist=midnight))["in_app"] == "delivered"


async def test_quiet_window_crossing_midnight_is_handled():
    pref = ChannelPref(min_severity="LOW", quiet_start=time(22, 0), quiet_end=time(8, 0))
    note = _note(severity="MEDIUM")

    assert pref.allows(note, datetime(2026, 3, 2, 23, 0, tzinfo=IST))[0] is False
    assert pref.allows(note, datetime(2026, 3, 2, 3, 0, tzinfo=IST))[0] is False
    assert pref.allows(note, datetime(2026, 3, 2, 12, 0, tzinfo=IST))[0] is True
