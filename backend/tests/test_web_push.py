"""Web Push actually sends now (GAPS N-4, N-9).

`WebPushChannel.send()` used to build a payload, log it, and return - no
`pywebpush` call, no HTTP request, nothing reaching a browser. A CRITICAL
alert is supposed to survive a closed tab specifically because of this
channel; a stub here means that guarantee silently did not exist. These tests
mock `pywebpush.webpush` itself (never a real push service) and check the one
thing that actually matters: was it called, for the right recipient, and does
a dead subscription get retired without losing the notification for anyone
else subscribed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import Notification
from alphadesk.notify.dispatcher import WebPushChannel

pytest.importorskip("pywebpush")

from pywebpush import WebPushException  # noqa: E402


def _note(user_id: str | None = "u1", severity: str = "CRITICAL") -> Notification:
    return Notification(
        id="n1", user_id=user_id, symbol="TCS", trigger_type="stop_loss",
        severity=severity, title="Stop hit", body="TCS crossed the stop",
        created_at=datetime.now(timezone.utc),
    )


def _channel() -> WebPushChannel:
    return WebPushChannel(vapid_public="pub", vapid_private="priv")


async def test_send_calls_pywebpush_for_the_addressed_users_subscription_only(monkeypatch):
    channel = _channel()
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})
    await channel.subscribe("u2", {"endpoint": "https://push.example/u2", "keys": {}})

    calls = []
    monkeypatch.setattr(
        "pywebpush.webpush", lambda **kw: calls.append(kw) or SimpleNamespace(status_code=201)
    )

    await channel.send(_note(user_id="u1"))

    assert len(calls) == 1
    assert calls[0]["subscription_info"]["endpoint"] == "https://push.example/u1"
    assert channel.sent[-1].id == "n1"


async def test_send_fans_out_a_desk_wide_notice_to_every_subscriber(monkeypatch):
    channel = _channel()
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})
    await channel.subscribe("u2", {"endpoint": "https://push.example/u2", "keys": {}})

    calls = []
    monkeypatch.setattr(
        "pywebpush.webpush", lambda **kw: calls.append(kw) or SimpleNamespace(status_code=201)
    )

    await channel.send(_note(user_id=None))

    endpoints = {c["subscription_info"]["endpoint"] for c in calls}
    assert endpoints == {"https://push.example/u1", "https://push.example/u2"}


async def test_a_410_retires_the_subscription_without_failing_the_send(monkeypatch):
    """The headline failure this guards: a dead endpoint must stop being
    retried forever, and must not take the whole delivery down with it."""
    channel = _channel()
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})

    def fake_webpush(**kw):
        raise WebPushException("gone", response=SimpleNamespace(status_code=410))

    monkeypatch.setattr("pywebpush.webpush", fake_webpush)

    await channel.send(_note(user_id="u1"))  # must not raise

    assert "u1" not in channel.subscriptions


async def test_a_transient_failure_is_reported_and_the_subscription_survives(monkeypatch):
    channel = _channel()
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})

    def fake_webpush(**kw):
        raise WebPushException("upstream unavailable", response=SimpleNamespace(status_code=503))

    monkeypatch.setattr("pywebpush.webpush", fake_webpush)

    with pytest.raises(RuntimeError):
        await channel.send(_note(user_id="u1"))

    assert "u1" in channel.subscriptions  # not a dead endpoint - keep it


async def test_one_dead_subscription_does_not_block_delivery_to_the_others(monkeypatch):
    channel = _channel()
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})
    await channel.subscribe("u2", {"endpoint": "https://push.example/u2", "keys": {}})

    def fake_webpush(**kw):
        if kw["subscription_info"]["endpoint"].endswith("u1"):
            raise WebPushException("gone", response=SimpleNamespace(status_code=404))
        return SimpleNamespace(status_code=201)

    monkeypatch.setattr("pywebpush.webpush", fake_webpush)

    await channel.send(_note(user_id=None))  # desk-wide, must not raise

    assert "u1" not in channel.subscriptions
    assert "u2" in channel.subscriptions


async def test_send_signs_with_vapid_claims_carrying_the_configured_subject(monkeypatch):
    channel = WebPushChannel(vapid_public="pub", vapid_private="priv", subject="mailto:ops@x.com")
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})

    captured = {}
    monkeypatch.setattr(
        "pywebpush.webpush",
        lambda **kw: captured.update(kw) or SimpleNamespace(status_code=201),
    )

    await channel.send(_note(user_id="u1"))

    assert captured["vapid_private_key"] == "priv"
    assert captured["vapid_claims"] == {"sub": "mailto:ops@x.com"}


# --------------------------------------------------------- persistence (N-4/N-9)


async def test_a_subscription_survives_a_restart():
    """The headline failure this guards: a user enables push, it works, the
    API restarts (a deploy, a crash, a routine redeploy) - and push silently
    stops, because the only copy of the subscription was a Python dict."""
    store = MemoryStore()
    channel = WebPushChannel(vapid_public="pub", vapid_private="priv", store=store)
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {"p256dh": "x"}})

    restarted = WebPushChannel(vapid_public="pub", vapid_private="priv", store=store)
    restored = await restarted.load()

    assert restored == 1
    assert restarted.subscriptions["u1"]["endpoint"] == "https://push.example/u1"


async def test_unsubscribe_removes_the_persisted_row_too():
    store = MemoryStore()
    channel = WebPushChannel(vapid_public="pub", vapid_private="priv", store=store)
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})
    await channel.unsubscribe("u1")

    restarted = WebPushChannel(vapid_public="pub", vapid_private="priv", store=store)
    await restarted.load()

    assert "u1" not in restarted.subscriptions


async def test_a_retired_dead_subscription_does_not_come_back_after_a_restart(monkeypatch):
    """A 410 retirement that only updated the in-memory dict would have the
    dead endpoint reappear on the next restart, right back where it started."""
    store = MemoryStore()
    channel = WebPushChannel(vapid_public="pub", vapid_private="priv", store=store)
    await channel.subscribe("u1", {"endpoint": "https://push.example/u1", "keys": {}})

    def fake_webpush(**kw):
        raise WebPushException("gone", response=SimpleNamespace(status_code=410))

    monkeypatch.setattr("pywebpush.webpush", fake_webpush)
    await channel.send(_note(user_id="u1"))

    restarted = WebPushChannel(vapid_public="pub", vapid_private="priv", store=store)
    await restarted.load()

    assert "u1" not in restarted.subscriptions


async def test_load_degrades_to_empty_when_the_store_fails():
    """A failed rehydrate must not stop the API from starting (mirrors the
    IdentityStore/PreferenceStore/RuleStore contract this follows)."""
    class _BrokenStore:
        async def get_push_subscriptions(self):
            raise RuntimeError("db unreachable")

    channel = WebPushChannel(vapid_public="pub", vapid_private="priv", store=_BrokenStore())
    restored = await channel.load()

    assert restored == 0
    assert channel.subscriptions == {}
