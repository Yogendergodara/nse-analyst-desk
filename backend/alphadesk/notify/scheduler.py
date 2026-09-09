"""The clock that fires digests (GAPS N-8).

`due_digest` answers "is a digest due for this user right now" and `build_digest`
assembles one. Nothing ever asked the question. Both functions were correct,
tested, and never called on a timer, so a user could subscribe to the pre-open
brief and simply never receive one.

The loop is deliberately dumb: wake up every minute, ask each subscriber whether
their slot has just passed *in their own timezone*, send once. Timezones are the
whole reason this cannot be a single cron at 08:45 — 08:45 is a different
instant for a user in London, and the schedule belongs to them, not to the
server's locale.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

from alphadesk.domain.types import Notification
from alphadesk.notify.preferences import DigestSlot, build_digest, due_digest

log = logging.getLogger(__name__)

# How often the loop wakes. Must be shorter than the match window below, or a
# slot can pass entirely between two ticks and never fire.
TICK_SECONDS = 60.0

# How long after the scheduled minute a digest still counts as due. Ten minutes
# absorbs a slow tick or a restart without sending yesterday's brief at noon.
WINDOW_MINUTES = 10


class DigestScheduler:
    """Fires each user's digests, once per slot per day, in their timezone."""

    def __init__(self, preferences, dispatcher=None, store=None) -> None:
        self.preferences = preferences
        self.dispatcher = dispatcher
        self.store = store
        # (user_id, slot) -> the local date it was last sent for. Keyed by date
        # so a restart inside the window does not re-send, and tomorrow does.
        self.sent: dict[tuple[str, DigestSlot], str] = {}
        self.fired = 0
        self.errors = 0

    # ------------------------------------------------------------------ once

    async def tick(self, now: datetime | None = None) -> list[dict]:
        """One pass over every subscriber. Returns the digests actually sent."""
        now = now or datetime.now(timezone.utc)
        sent: list[dict] = []

        for user_id, prefs in list(self.preferences.preferences.items()):
            if not prefs.digests:
                continue

            slot = due_digest(prefs, now, window_minutes=WINDOW_MINUTES)
            if slot is None:
                continue

            local_date = prefs.local_now(now).date().isoformat()
            if self.sent.get((user_id, slot)) == local_date:
                continue                    # already sent this one today

            try:
                digest = await self._send(user_id, slot, now)
            except Exception as exc:
                # One user's broken digest must not stop everyone else's.
                self.errors += 1
                log.warning("digest failed for %s (%s): %s", user_id, slot, exc)
                continue

            self.sent[(user_id, slot)] = local_date
            self.fired += 1
            sent.append(digest)

        return sent

    async def _send(self, user_id: str, slot: DigestSlot, now: datetime) -> dict:
        pending = await self._pending_for(user_id)
        payload = build_digest(slot, pending)

        note = Notification(
            id=str(uuid.uuid4()), user_id=user_id, symbol=None,
            trigger_type="digest", severity="LOW",
            title=payload["title"], body=payload["body"],
            payload={"slot": payload["slot"], "count": payload["count"]},
            created_at=now,
        )

        if self.store is not None:
            await self.store.save_notification(
                note, dedup_key=f"digest:{slot.value}", state_hash=""
            )
        if self.dispatcher is not None:
            await self.dispatcher.dispatch(note)

        log.info("digest %s sent to %s (%d items)", slot.value, user_id, payload["count"])
        return {"user_id": user_id, **payload}

    async def _pending_for(self, user_id: str) -> list:
        """What this user has not already seen.

        A digest of alerts they already read is noise; this is where throttled
        and quiet-hours items go, so nothing is lost - only batched.
        """
        if self.store is None:
            return []
        try:
            return await self.store.get_notifications(
                unread_only=True, limit=200, user_id=user_id
            )
        except Exception as exc:
            log.warning("could not read notifications for %s: %s", user_id, exc)
            return []

    # ------------------------------------------------------------------ loop

    async def run(self) -> None:
        """Wake every minute and check. Never dies on one bad pass."""
        try:
            while True:
                await asyncio.sleep(TICK_SECONDS)
                try:
                    await self.tick()
                except Exception as exc:
                    self.errors += 1
                    log.warning("digest tick failed: %s", exc)
        except asyncio.CancelledError:
            raise

    def stats(self) -> dict:
        return {
            "subscribers": sum(
                1 for p in self.preferences.preferences.values() if p.digests
            ),
            "fired": self.fired,
            "errors": self.errors,
            "sent_today": len(self.sent),
        }
