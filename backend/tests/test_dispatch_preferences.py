"""The dispatcher obeys the user (GAPS N-5, N-10).

Preferences, quiet hours, per-trigger channel selection and the per-user
timezone were all implemented, exposed over working routes, and persisted. The
delivery path consulted none of them — it checked a global per-channel default
against a hard-coded IST clock and sent.

So a user could disable stop-loss alerts, set quiet hours from 22:00 and choose
email only, and still be woken at 3am by a push for a trigger they had turned
off. Every control worked except the one that decides.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, time, timezone


from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import Notification
from alphadesk.notify.dispatcher import Dispatcher
from alphadesk.notify.preferences import (
    Channel, IdentityStore, PreferenceStore,
)


class _Recorder:
    """A channel that records what reached it."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.sent: list[Notification] = []

    async def send(self, note: Notification) -> None:
        self.sent.append(note)


def _note(user_id: str | None = "u1", trigger: str = "stop_hit",
          severity: str = "HIGH") -> Notification:
    return Notification(
        id=f"n-{trigger}-{severity}", user_id=user_id, symbol="TCS",
        trigger_type=trigger, severity=severity,
        title="TCS: stop-loss breached", body="down 12%",
        created_at=datetime.now(timezone.utc),
    )


def _desk(prefs: PreferenceStore, identities: IdentityStore | None = None):
    store = MemoryStore()
    dispatcher = Dispatcher(store=store)
    in_app, email = _Recorder("in_app"), _Recorder("email")
    dispatcher.register(in_app)
    dispatcher.register(email)
    dispatcher.preferences = prefs
    dispatcher.identities = identities
    return dispatcher, in_app, email


def _verified(user_id: str, *channels: Channel) -> IdentityStore:
    identities = IdentityStore()
    for channel in channels:
        identity = identities.add(user_id, channel, f"{user_id}@example.com")
        identities.verify(identity.verification_token)
    return identities


# ===========================================================================
# the control that was being ignored
# ===========================================================================


def test_a_disabled_trigger_is_not_delivered():
    """The headline failure: a user turns off stop-loss alerts and receives
    them anyway."""
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=False)
    dispatcher, in_app, email = _desk(
        prefs, _verified("u1", Channel.IN_APP, Channel.EMAIL)
    )

    results = asyncio.run(dispatcher.dispatch(_note()))

    assert in_app.sent == [] and email.sent == []
    assert set(results.values()) == {"suppressed"}


def test_the_suppression_reason_is_recorded():
    """Nothing is dropped silently — someone will ask why an alert never
    arrived."""
    store = MemoryStore()
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=False)

    dispatcher = Dispatcher(store=store)
    dispatcher.register(_Recorder("in_app"))
    dispatcher.preferences = prefs
    dispatcher.identities = _verified("u1", Channel.IN_APP)

    async def go():
        await dispatcher.dispatch(_note())
        return await store.get_deliveries("n-stop_hit-HIGH")

    deliveries = asyncio.run(go())
    assert deliveries
    assert any("disabled" in (d.get("suppressed_reason") or "") for d in deliveries)


def test_an_enabled_trigger_is_delivered_to_the_chosen_channel():
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=True, channels=["in_app"])
    dispatcher, in_app, email = _desk(
        prefs, _verified("u1", Channel.IN_APP, Channel.EMAIL)
    )

    asyncio.run(dispatcher.dispatch(_note()))

    assert len(in_app.sent) == 1
    assert email.sent == [], "a channel the user did not choose was used anyway"


def test_a_severity_floor_is_respected():
    prefs = PreferenceStore()
    prefs.set_trigger(
        "u1", "verdict_change", enabled=True, min_severity="CRITICAL",
        channels=["in_app"],
    )
    dispatcher, in_app, _ = _desk(prefs, _verified("u1", Channel.IN_APP))

    asyncio.run(dispatcher.dispatch(_note(trigger="verdict_change", severity="LOW")))

    assert in_app.sent == []


# ===========================================================================
# quiet hours, in the user's own timezone
# ===========================================================================


def test_quiet_hours_suppress_a_routine_alert():
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=True, channels=["in_app"])
    user = prefs.get("u1")
    user.quiet_start, user.quiet_end = time(0, 0), time(23, 59)   # always quiet

    dispatcher, in_app, _ = _desk(prefs, _verified("u1", Channel.IN_APP))
    asyncio.run(dispatcher.dispatch(_note(severity="HIGH")))

    assert in_app.sent == []


def test_a_critical_alert_still_gets_through_quiet_hours():
    """A stop breached at 3am is exactly what someone wants waking up for.
    Quiet hours must not become a mute button on the worst news."""
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=True, channels=["in_app"])
    user = prefs.get("u1")
    user.quiet_start, user.quiet_end = time(0, 0), time(23, 59)

    dispatcher, in_app, _ = _desk(prefs, _verified("u1", Channel.IN_APP))
    asyncio.run(dispatcher.dispatch(_note(severity="CRITICAL")))

    assert len(in_app.sent) == 1


def test_quiet_hours_are_evaluated_in_the_users_timezone():
    """Someone in London on IST quiet hours would be silenced through their own
    afternoon and paged through their own night."""
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=True, channels=["in_app"])
    user = prefs.get("u1")
    user.timezone = "America/New_York"
    user.quiet_start, user.quiet_end = time(22, 0), time(7, 0)

    # 05:00 UTC is midnight in New York (quiet) and 10:30 in Mumbai (not).
    at_utc = datetime(2025, 6, 2, 5, 0, tzinfo=timezone.utc)
    assert user.in_quiet_hours(at_utc) is True

    user.timezone = "Asia/Kolkata"
    assert user.in_quiet_hours(at_utc) is False


def test_an_unknown_timezone_falls_back_rather_than_raising():
    prefs = PreferenceStore()
    user = prefs.get("u1")
    user.timezone = "Mars/Olympus_Mons"

    assert user.in_quiet_hours(datetime.now(timezone.utc)) in (True, False)


# ===========================================================================
# addresses
# ===========================================================================


def test_a_channel_with_no_verified_address_is_skipped_with_a_reason():
    """Not a preference failure — there is simply nowhere to send it."""
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=True, channels=["email"])
    dispatcher, _, email = _desk(prefs, _verified("u1", Channel.IN_APP))

    results = asyncio.run(dispatcher.dispatch(_note()))

    assert email.sent == []
    assert results.get("email") == "suppressed"


def test_a_verified_address_is_used():
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=True, channels=["email"])
    dispatcher, _, email = _desk(prefs, _verified("u1", Channel.EMAIL))

    asyncio.run(dispatcher.dispatch(_note()))

    assert len(email.sent) == 1


# ===========================================================================
# what must not change
# ===========================================================================


def test_a_desk_wide_notice_is_not_filtered_by_one_users_preferences():
    """A regime change belongs to nobody. Routing it through a user's settings
    would mean whoever happens to be first in the dict decides."""
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=False)
    dispatcher, in_app, _ = _desk(prefs, _verified("u1", Channel.IN_APP))

    asyncio.run(dispatcher.dispatch(_note(user_id=None)))

    assert len(in_app.sent) == 1


def test_a_deployment_with_no_preference_store_still_delivers():
    """The per-channel defaults must keep working on their own."""
    dispatcher, in_app, email = _desk(prefs=None)
    dispatcher.preferences = None

    asyncio.run(dispatcher.dispatch(_note()))

    assert len(in_app.sent) == 1 and len(email.sent) == 1


def test_a_user_who_never_set_preferences_gets_the_defaults():
    """An empty preference record must not mean silence."""
    prefs = PreferenceStore()
    dispatcher, in_app, _ = _desk(prefs, _verified("u1", Channel.IN_APP))

    asyncio.run(dispatcher.dispatch(_note(severity="CRITICAL")))

    assert len(in_app.sent) == 1
