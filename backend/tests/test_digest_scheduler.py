"""Digests actually fire (GAPS N-8).

`due_digest` and `build_digest` were both correct and both tested. Nothing ever
called them on a timer, so a user could subscribe to the pre-open brief and
never receive one — the subscription persisted, the schedule existed, and no
clock ever asked the question.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone


from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import Notification
from alphadesk.notify.preferences import DIGEST_TIMES, DigestSlot, PreferenceStore
from alphadesk.notify.scheduler import DigestScheduler


class _Dispatcher:
    def __init__(self) -> None:
        self.sent: list[Notification] = []

    async def dispatch(self, note: Notification) -> dict:
        self.sent.append(note)
        return {"in_app": "delivered"}


def _at(slot: DigestSlot, tz: str = "Asia/Kolkata", offset_minutes: int = 1) -> datetime:
    """A UTC instant `offset_minutes` after the slot's local time."""
    from zoneinfo import ZoneInfo

    target = DIGEST_TIMES[slot]
    local = datetime(2025, 6, 2, target.hour, target.minute, tzinfo=ZoneInfo(tz))
    return (local + timedelta(minutes=offset_minutes)).astimezone(timezone.utc)


def _subscriber(slot: DigestSlot, tz: str = "Asia/Kolkata") -> PreferenceStore:
    prefs = PreferenceStore()
    user = prefs.get("u1")
    user.digests = {slot}
    user.timezone = tz
    return prefs


def run(coroutine):
    return asyncio.run(coroutine)


# ===========================================================================
# firing
# ===========================================================================


def test_a_subscribed_digest_fires_at_its_slot():
    prefs = _subscriber(DigestSlot.PRE_OPEN)
    dispatcher = _Dispatcher()
    scheduler = DigestScheduler(prefs, dispatcher=dispatcher, store=MemoryStore())

    sent = run(scheduler.tick(_at(DigestSlot.PRE_OPEN)))

    assert len(sent) == 1
    assert sent[0]["slot"] == "pre_open"
    assert len(dispatcher.sent) == 1
    assert dispatcher.sent[0].trigger_type == "digest"


def test_nothing_fires_outside_the_window():
    prefs = _subscriber(DigestSlot.PRE_OPEN)
    scheduler = DigestScheduler(prefs, dispatcher=_Dispatcher(), store=MemoryStore())

    assert run(scheduler.tick(_at(DigestSlot.PRE_OPEN, offset_minutes=180))) == []


def test_a_slot_the_user_did_not_subscribe_to_does_not_fire():
    prefs = _subscriber(DigestSlot.PRE_OPEN)
    scheduler = DigestScheduler(prefs, dispatcher=_Dispatcher(), store=MemoryStore())

    assert run(scheduler.tick(_at(DigestSlot.POST_CLOSE))) == []


def test_a_user_with_no_digests_is_skipped():
    prefs = PreferenceStore()
    prefs.get("u1")                       # exists, subscribes to nothing
    scheduler = DigestScheduler(prefs, dispatcher=_Dispatcher(), store=MemoryStore())

    assert run(scheduler.tick(_at(DigestSlot.PRE_OPEN))) == []


def test_each_slot_fires_only_once_a_day():
    """The loop wakes every minute and the window is ten. Without a guard the
    same brief arrives ten times."""
    prefs = _subscriber(DigestSlot.MID_SESSION)
    dispatcher = _Dispatcher()
    scheduler = DigestScheduler(prefs, dispatcher=dispatcher, store=MemoryStore())

    for minute in range(1, 8):
        run(scheduler.tick(_at(DigestSlot.MID_SESSION, offset_minutes=minute)))

    assert len(dispatcher.sent) == 1


def test_it_fires_again_the_next_day():
    """A once-per-day guard that never resets is a digest you receive once."""
    prefs = _subscriber(DigestSlot.PRE_OPEN)
    dispatcher = _Dispatcher()
    scheduler = DigestScheduler(prefs, dispatcher=dispatcher, store=MemoryStore())

    today = _at(DigestSlot.PRE_OPEN)
    run(scheduler.tick(today))
    run(scheduler.tick(today + timedelta(days=1)))

    assert len(dispatcher.sent) == 2


# ===========================================================================
# timezones — the reason this cannot be one cron
# ===========================================================================


def test_the_slot_is_the_users_local_time_not_the_servers():
    """08:45 is a different instant in London. The schedule belongs to the
    user, not to the server's locale."""
    mumbai = _subscriber(DigestSlot.PRE_OPEN, tz="Asia/Kolkata")
    london = _subscriber(DigestSlot.PRE_OPEN, tz="Europe/London")

    at_mumbai_open = _at(DigestSlot.PRE_OPEN, tz="Asia/Kolkata")

    fired_mumbai = run(
        DigestScheduler(mumbai, _Dispatcher(), MemoryStore()).tick(at_mumbai_open)
    )
    fired_london = run(
        DigestScheduler(london, _Dispatcher(), MemoryStore()).tick(at_mumbai_open)
    )

    assert len(fired_mumbai) == 1
    assert fired_london == [], "a London user was sent the brief at their 04:15"


def test_a_london_user_gets_it_at_their_own_time():
    london = _subscriber(DigestSlot.PRE_OPEN, tz="Europe/London")
    scheduler = DigestScheduler(london, _Dispatcher(), MemoryStore())

    assert len(run(scheduler.tick(_at(DigestSlot.PRE_OPEN, tz="Europe/London")))) == 1


# ===========================================================================
# content
# ===========================================================================


def test_the_digest_carries_the_users_unread_alerts():
    """This is where throttled and quiet-hours items go, so nothing is lost —
    only batched."""
    store = MemoryStore()
    prefs = _subscriber(DigestSlot.POST_CLOSE)
    dispatcher = _Dispatcher()

    async def go():
        for i in range(3):
            await store.save_notification(
                Notification(
                    id=f"n{i}", user_id="u1", symbol="TCS", trigger_type="stop_hit",
                    severity="HIGH", title=f"alert {i}", body="",
                    created_at=datetime.now(timezone.utc),
                ),
                dedup_key=f"k{i}", state_hash="",
            )
        scheduler = DigestScheduler(prefs, dispatcher=dispatcher, store=store)
        return await scheduler.tick(_at(DigestSlot.POST_CLOSE))

    sent = run(go())

    assert sent[0]["count"] == 3
    assert "alert 0" in sent[0]["body"]


def test_another_users_alerts_never_appear_in_this_digest():
    store = MemoryStore()
    prefs = _subscriber(DigestSlot.POST_CLOSE)

    async def go():
        await store.save_notification(
            Notification(
                id="theirs", user_id="someone-else", symbol="SECRETCO",
                trigger_type="stop_hit", severity="HIGH",
                title="SECRETCO breached", body="",
                created_at=datetime.now(timezone.utc),
            ),
            dedup_key="k", state_hash="",
        )
        scheduler = DigestScheduler(prefs, dispatcher=_Dispatcher(), store=store)
        return await scheduler.tick(_at(DigestSlot.POST_CLOSE))

    sent = run(go())
    assert "SECRETCO" not in sent[0]["body"]


def test_a_quiet_day_still_sends_something_honest():
    prefs = _subscriber(DigestSlot.PRE_OPEN)
    scheduler = DigestScheduler(prefs, _Dispatcher(), MemoryStore())

    sent = run(scheduler.tick(_at(DigestSlot.PRE_OPEN)))

    assert sent[0]["count"] == 0
    assert "Nothing to report" in sent[0]["body"]


def test_the_digest_is_addressed_to_its_subscriber():
    prefs = _subscriber(DigestSlot.PRE_OPEN)
    dispatcher = _Dispatcher()
    scheduler = DigestScheduler(prefs, dispatcher, MemoryStore())

    run(scheduler.tick(_at(DigestSlot.PRE_OPEN)))

    assert dispatcher.sent[0].user_id == "u1"


# ===========================================================================
# robustness
# ===========================================================================


def test_one_broken_subscriber_does_not_stop_the_others():
    class _Exploding:
        async def dispatch(self, note):
            if note.user_id == "bad":
                raise RuntimeError("channel exploded")
            return {}

    prefs = PreferenceStore()
    for user_id in ("bad", "good"):
        user = prefs.get(user_id)
        user.digests = {DigestSlot.PRE_OPEN}

    scheduler = DigestScheduler(prefs, _Exploding(), MemoryStore())
    sent = run(scheduler.tick(_at(DigestSlot.PRE_OPEN)))

    assert [d["user_id"] for d in sent] == ["good"]
    assert scheduler.errors == 1


def test_a_failed_send_is_retried_the_next_tick():
    """It must not be marked sent when it was not."""
    class _FlakyOnce:
        def __init__(self) -> None:
            self.calls = 0

        async def dispatch(self, note):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient")
            return {}

    prefs = _subscriber(DigestSlot.PRE_OPEN)
    dispatcher = _FlakyOnce()
    scheduler = DigestScheduler(prefs, dispatcher, MemoryStore())

    assert run(scheduler.tick(_at(DigestSlot.PRE_OPEN, offset_minutes=1))) == []
    assert len(run(scheduler.tick(_at(DigestSlot.PRE_OPEN, offset_minutes=2)))) == 1


def test_an_unreadable_store_still_sends_an_empty_digest():
    class _Broken:
        async def get_notifications(self, **kwargs):
            raise ConnectionError("database is down")

        async def save_notification(self, *args, **kwargs):
            return None

    prefs = _subscriber(DigestSlot.PRE_OPEN)
    scheduler = DigestScheduler(prefs, _Dispatcher(), _Broken())

    sent = run(scheduler.tick(_at(DigestSlot.PRE_OPEN)))
    assert len(sent) == 1


def test_stats_report_what_the_scheduler_is_doing():
    prefs = _subscriber(DigestSlot.PRE_OPEN)
    scheduler = DigestScheduler(prefs, _Dispatcher(), MemoryStore())
    run(scheduler.tick(_at(DigestSlot.PRE_OPEN)))

    stats = scheduler.stats()
    assert stats["subscribers"] == 1
    assert stats["fired"] == 1
    assert stats["errors"] == 0


def test_the_tick_interval_is_shorter_than_the_window():
    """Otherwise a slot can pass entirely between two ticks and never fire."""
    from alphadesk.notify import scheduler as module

    assert module.TICK_SECONDS / 60 < module.WINDOW_MINUTES
