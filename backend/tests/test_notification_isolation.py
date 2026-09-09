"""A notification reaches its recipient and nobody else (GAPS A-3, N-*).

Same class of bug as the portfolio: `notifications.user_id` was in the schema
with a foreign key from the start, and every read ignored it. A stop-loss alert
names the symbol, the quantity and the size of the loss — so an unscoped feed
leaks exactly the holdings the portfolio fix stopped leaking.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.api.ws_endpoint import Hub
from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import Notification, PositionHealth, Verdict
from alphadesk.notify.dispatcher import InAppChannel
from alphadesk.notify.triggers import TriggerEngine

PASSWORD = "Str0ng!Passphrase42"


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(autouse=True)
def _fresh_limiter(client):
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    yield


def _auth(client, email: str) -> dict:
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    token = client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _note(user_id: str | None, symbol: str = "TCS") -> Notification:
    return Notification(
        id=f"n-{user_id}-{symbol}", user_id=user_id, symbol=symbol,
        trigger_type="stop_hit", severity="HIGH",
        title=f"{symbol}: stop-loss breached", body="down 12%",
        created_at=datetime.now(timezone.utc),
    )


def _health(user_id: str, symbol: str = "TCS") -> PositionHealth:
    return PositionHealth(
        position_id=f"p-{user_id}", user_id=user_id, symbol=symbol,
        ltp=90.0, qty=10, avg_price=100.0, invested=1000.0, current_value=900.0,
        pnl_abs=-100.0, pnl_pct=-10.0, net_pnl_after_costs=-115.0,
        health_score=25.0, verdict=Verdict.EXIT,
        reason="stop-loss breached", drivers={}, days_held=5,
    )


# ------------------------------------------------------------------ the store


def test_a_personal_notification_reaches_only_its_recipient():
    store = MemoryStore()

    async def run():
        await store.save_notification(_note("u1"), dedup_key="k1", state_hash="")
        await store.save_notification(_note("u2", "INFY"), dedup_key="k2", state_hash="")
        return (
            await store.get_notifications(user_id="u1"),
            await store.get_notifications(user_id="u2"),
        )

    one, two = asyncio.run(run())

    assert [n.symbol for n in one] == ["TCS"]
    assert [n.symbol for n in two] == ["INFY"]


def test_a_desk_wide_notice_reaches_everyone():
    """A regime change belongs to no one and must not be filtered away."""
    store = MemoryStore()

    async def run():
        await store.save_notification(_note(None, "NIFTY"), dedup_key="k", state_hash="")
        return await store.get_notifications(user_id="anyone")

    assert [n.symbol for n in asyncio.run(run())] == ["NIFTY"]


def test_one_user_cannot_mark_anothers_notification_read():
    """Marking it read makes it vanish from the owner's feed — a silent way to
    suppress someone else's stop-loss alert."""
    store = MemoryStore()

    async def run():
        await store.save_notification(_note("u1"), dedup_key="k", state_hash="")
        stolen = await store.mark_notification_read("n-u1-TCS", user_id="u2")
        owned = await store.mark_notification_read("n-u1-TCS", user_id="u1")
        return stolen, owned

    stolen, owned = asyncio.run(run())

    assert stolen is False
    assert owned is True


# ------------------------------------------------------------------ dedup


def test_two_users_holding_the_same_stock_both_get_alerted():
    """Keyed on the symbol alone, the first user to breach a stop in RELIANCE
    suppressed that alert for everyone else holding it — the people who most
    needed to hear it."""
    engine = TriggerEngine()

    notes = engine.evaluate_positions([_health("u1", "RELIANCE"), _health("u2", "RELIANCE")])

    recipients = {n.user_id for n in notes}
    assert recipients == {"u1", "u2"}, f"one alert was suppressed: {recipients}"


def test_the_same_user_is_not_alerted_twice_for_one_state():
    """Per-recipient dedup must not weaken dedup itself."""
    engine = TriggerEngine()
    health = _health("u1", "RELIANCE")

    first = engine.evaluate_positions([health])
    second = engine.evaluate_positions([health])

    assert len(first) == 1
    assert second == [], "the same unchanged state notified twice"


def test_an_emitted_alert_names_its_recipient():
    engine = TriggerEngine()
    notes = engine.evaluate_positions([_health("u7")])
    assert notes and notes[0].user_id == "u7"


# ------------------------------------------------------------------ websocket


class _FakeSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_json(self, frame: dict) -> None:
        self.sent.append(frame)

    async def close(self, code: int = 1000) -> None:
        pass


def _hub_with(*user_ids: str):
    hub = Hub()
    sockets = {}
    for user_id in user_ids:
        connection = hub.registry.open()
        socket = _FakeSocket()
        hub.sockets[connection.id] = socket
        hub.registry.authenticate(connection.id, user_id)
        sockets[user_id] = socket
    return hub, sockets


def test_an_addressed_alert_goes_to_one_user_only():
    hub, sockets = _hub_with("u1", "u2")

    delivered = asyncio.run(hub.broadcast("alerts", {"title": "stop hit"}, "u1"))

    assert delivered == 1
    assert len(sockets["u1"].sent) == 1
    assert sockets["u2"].sent == [], "the alert reached the wrong user"


def test_one_user_with_two_devices_gets_it_on_both():
    hub, _ = _hub_with("u1")
    second = hub.registry.open()
    socket = _FakeSocket()
    hub.sockets[second.id] = socket
    hub.registry.authenticate(second.id, "u1")

    delivered = asyncio.run(hub.broadcast("alerts", {"title": "stop hit"}, "u1"))

    assert delivered == 2


def test_an_unaddressed_frame_still_reaches_everyone():
    hub, sockets = _hub_with("u1", "u2")

    asyncio.run(hub.broadcast("picks.updated", {"count": 10}))

    assert sockets["u1"].sent and sockets["u2"].sent


def test_an_addressed_alert_is_not_replayable_by_a_stranger():
    """It must not enter the shared replay buffer: anyone resuming from an
    earlier sequence number would then read another user's alert."""
    hub, sockets = _hub_with("u1", "u2")
    before = hub.buffer.latest_sequence

    asyncio.run(hub.broadcast("alerts", {"title": "u1 only"}, "u1"))

    assert hub.buffer.latest_sequence == before, (
        "a personal alert was written into the shared replay buffer"
    )


def test_the_in_app_channel_addresses_what_it_sends():
    captured = []

    async def fake_broadcast(channel, payload, user_id=None):
        captured.append((channel, user_id))

    channel = InAppChannel(broadcast=fake_broadcast)
    asyncio.run(channel.send(_note("u9")))

    assert captured == [("alerts", "u9")]


# ------------------------------------------------------------------ over HTTP


def test_the_deliveries_endpoint_requires_authentication(client):
    """A delivery record names the channel and the address it was sent to, so
    an open endpoint hands out email addresses to anyone who can guess an id."""
    response = client.get("/api/notifications/some-id/deliveries")
    assert response.status_code in (401, 403)


def test_deliveries_for_someone_elses_notification_are_not_readable(client):
    stranger = _auth(client, "notif-stranger@example.com")
    response = client.get("/api/notifications/n-u1-TCS/deliveries", headers=stranger)
    assert response.status_code == 404


def test_the_notification_feed_is_scoped_to_the_caller(client):
    """Plant a personal alert for someone else, then read the feed as a
    different account and confirm it is not there."""
    alice = _auth(client, "notif-alice@example.com")
    bob = _auth(client, "notif-bob@example.com")

    alice_id = client.get("/api/auth/me", headers=alice).json()["user"]["id"]
    planted = Notification(
        id="planted-for-alice", user_id=alice_id, symbol="SECRETCO",
        trigger_type="stop_hit", severity="HIGH",
        title="SECRETCO: stop-loss breached", body="alice is down 40%",
        created_at=datetime.now(timezone.utc),
    )
    asyncio.run(app_module.STATE["store"].save_notification(
        planted, dedup_key="planted", state_hash=""
    ))

    seen_by_alice = client.get("/api/notifications", headers=alice).json()["items"]
    seen_by_bob = client.get("/api/notifications", headers=bob).json()["items"]

    assert "SECRETCO" in [n["symbol"] for n in seen_by_alice], (
        "the owner cannot see their own alert"
    )
    assert "SECRETCO" not in [n["symbol"] for n in seen_by_bob], (
        "bob is reading alice's position alerts"
    )
