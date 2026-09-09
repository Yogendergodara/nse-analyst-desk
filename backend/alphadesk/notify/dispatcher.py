"""Multi-channel delivery with per-channel independence and retries (spec 5.7).

Every attempt is recorded — queued / sent / delivered / failed / suppressed —
so "did the user actually get warned?" is an auditable question rather than a
hope. A dead channel never blocks the others (NFR-306), and CRITICAL alerts are
retried with backoff before landing in a dead-letter queue (NFR-305).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import time
from typing import Protocol

from alphadesk.data.store import Store
from alphadesk.domain.constants import IST
from alphadesk.domain.types import Notification

log = logging.getLogger(__name__)

DISCLAIMER = "Educational use only. Not investment advice."

SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


class Channel(Protocol):
    name: str
    async def send(self, note: Notification) -> None: ...


class InAppChannel:
    """Delivered over the WebSocket hub; the broadcast callback is injected."""

    name = "in_app"

    def __init__(self, broadcast=None) -> None:
        self.broadcast = broadcast
        self.sent: list[Notification] = []

    async def send(self, note: Notification) -> None:
        self.sent.append(note)
        if self.broadcast:
            # Addressed when the alert belongs to someone. A desk-wide notice
            # (a regime change) carries no owner and reaches everyone.
            await self.broadcast(
                "alerts", note.model_dump(mode="json"), note.user_id
            )


class WebhookChannel:
    """Generic HTTP channel — covers Telegram, Slack and custom endpoints."""

    name = "webhook"

    def __init__(self, url: str, name: str = "webhook", timeout: float = 5.0) -> None:
        self.url = url
        self.name = name
        self.timeout = timeout

    async def send(self, note: Notification) -> None:
        import httpx

        text = f"[{note.severity}] {note.title}\n{note.body}\n\n{DISCLAIMER}"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(self.url, json={"text": text, "notification": note.model_dump(mode="json")})
            resp.raise_for_status()


class EmailChannel:
    """SMTP. Runs the blocking send in a thread so it cannot stall the loop."""

    name = "email"

    def __init__(self, host: str, port: int, user: str, password: str, sender: str,
                 recipients: list[str], use_tls: bool = True) -> None:
        self.host, self.port = host, port
        self.user, self.password = user, password
        self.sender, self.recipients = sender, recipients
        self.use_tls = use_tls

    def _send_sync(self, note: Notification) -> None:
        import smtplib
        from email.message import EmailMessage

        msg = EmailMessage()
        msg["Subject"] = f"[AlphaDesk {note.severity}] {note.title}"
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        msg.set_content(f"{note.body}\n\n--\n{DISCLAIMER}")

        with smtplib.SMTP(self.host, self.port, timeout=10) as smtp:
            if self.use_tls:
                smtp.starttls()
            if self.user:
                smtp.login(self.user, self.password)
            smtp.send_message(msg)

    async def send(self, note: Notification) -> None:
        await asyncio.to_thread(self._send_sync, note)


class _DeadSubscription(Exception):
    """The push service told us this endpoint will never accept another
    message (404/410). Distinct from every other failure, which may be
    transient and worth a retry."""


class WebPushChannel:
    """Browser push via VAPID (N-4).

    Delivery is genuinely best-effort: a closed browser receives nothing, and a
    410 from the push service means the subscription is dead and must be
    retired rather than retried (N-9).

    Subscriptions are written through to `store` when one is attached, and
    rehydrated by `load()` at startup - held only in the `subscriptions` dict
    before this, a restart silently dropped every one of them and push alerts
    stopped with no error anywhere a human was likely to see it.
    """

    name = "web_push"

    def __init__(self, vapid_public: str = "", vapid_private: str = "",
                 subject: str = "mailto:ops@alphadesk.local", store=None) -> None:
        self.vapid_public = vapid_public
        self.vapid_private = vapid_private
        self.subject = subject
        self.subscriptions: dict[str, dict] = {}
        self.sent: list[Notification] = []
        self.store = store

    @property
    def configured(self) -> bool:
        return bool(self.vapid_public and self.vapid_private)

    async def load(self) -> int:
        """Rehydrate from the database. Never raises: a failure here must
        degrade to an empty working set, not stop the API from starting."""
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_push_subscriptions()
        except Exception as exc:
            log.warning("could not load push subscriptions (%s)", exc)
            return 0
        self.subscriptions = dict(rows)
        return len(rows)

    async def subscribe(self, user_id: str, subscription: dict) -> None:
        self.subscriptions[user_id] = subscription
        if self.store is not None:
            try:
                await self.store.save_push_subscription(user_id, subscription)
            except Exception as exc:
                log.warning("could not persist push subscription for %s (%s)", user_id, exc)

    async def unsubscribe(self, user_id: str) -> None:
        self.subscriptions.pop(user_id, None)
        if self.store is not None:
            try:
                await self.store.delete_push_subscription(user_id)
            except Exception as exc:
                log.warning("could not delete persisted push subscription for %s (%s)", user_id, exc)

    def _send_one(self, subscription: dict, payload: dict) -> None:
        """Runs off the event loop thread: pywebpush is a blocking `requests`
        call, and a slow or hanging push service must not stall the loop
        every other channel and the API itself share."""
        from pywebpush import WebPushException, webpush

        try:
            webpush(
                subscription_info=subscription,
                data=json.dumps(payload),
                vapid_private_key=self.vapid_private,
                vapid_claims={"sub": self.subject},
                ttl=86400,
            )
        except WebPushException as exc:
            if exc.status_code in (404, 410):
                raise _DeadSubscription from exc
            raise

    async def send(self, note: Notification) -> None:
        if not self.configured:
            raise RuntimeError("web push is not configured (no VAPID keys)")
        if not self.subscriptions:
            raise RuntimeError("no push subscriptions registered")

        # Addressed the same way the in-app channel is: a name owner gets only
        # their own subscription, a desk-wide notice (no owner) reaches every
        # subscriber (§0b).
        if note.user_id is not None:
            targets = (
                {note.user_id: self.subscriptions[note.user_id]}
                if note.user_id in self.subscriptions else {}
            )
        else:
            targets = dict(self.subscriptions)

        if not targets:
            raise RuntimeError(f"no push subscription for user {note.user_id}")

        payload = {
            "title": f"[{note.severity}] {note.title}",
            "body": note.body,
            "tag": f"{note.trigger_type}:{note.symbol or 'portfolio'}",
            "data": {"symbol": note.symbol, "severity": note.severity,
                     "deep_link": f"/stock/{note.symbol}" if note.symbol else "/notifications"},
        }

        errors: list[str] = []
        for user_id, subscription in targets.items():
            try:
                await asyncio.to_thread(self._send_one, subscription, payload)
            except _DeadSubscription:
                log.info("push subscription for %s is dead - retiring it", user_id)
                await self.unsubscribe(user_id)
            except Exception as exc:
                errors.append(f"{user_id}: {exc}")

        self.sent.append(note)
        if errors:
            raise RuntimeError("; ".join(errors))


@dataclass
class ChannelPref:
    """Per-channel routing rules (FR-921, FR-924)."""

    enabled: bool = True
    min_severity: str = "MEDIUM"
    quiet_start: time | None = None
    quiet_end: time | None = None

    def allows(self, note: Notification, now_ist) -> tuple[bool, str | None]:
        if not self.enabled:
            return False, "channel disabled"
        if SEVERITY_RANK[note.severity] < SEVERITY_RANK[self.min_severity]:
            return False, f"below {self.min_severity} severity floor"
        if note.severity == "CRITICAL":
            return True, None                       # CRITICAL ignores quiet hours
        if self.quiet_start and self.quiet_end:
            t = now_ist.time()
            quiet = (
                self.quiet_start <= t < self.quiet_end
                if self.quiet_start < self.quiet_end
                else (t >= self.quiet_start or t < self.quiet_end)   # window crosses midnight
            )
            if quiet:
                return False, "quiet hours"
        return True, None


@dataclass
class Dispatcher:
    store: Store
    channels: dict[str, Channel] = field(default_factory=dict)
    prefs: dict[str, ChannelPref] = field(default_factory=dict)
    max_attempts: int = 3
    base_backoff: float = 0.2
    dead_letter: list[dict] = field(default_factory=list)
    # The user's own settings. Without this the per-channel defaults above are
    # the only thing consulted, and every preference the UI collects is decor.
    preferences: object | None = None
    identities: object | None = None

    def register(self, channel: Channel, pref: ChannelPref | None = None) -> None:
        self.channels[channel.name] = channel
        self.prefs[channel.name] = pref or ChannelPref()

    def _user_routing(self, note: Notification) -> tuple[set[str], dict[str, str]] | None:
        """Which channels this user wants for this alert, and why not the rest.

        Returns None when there is nothing to consult - a desk-wide notice, or
        a deployment with no preference store - in which case the per-channel
        defaults apply as before.
        """
        if self.preferences is None or not getattr(note, "user_id", None):
            return None

        from alphadesk.notify.preferences import Channel as PrefChannel

        prefs = self.preferences.get(note.user_id)

        # Available means "we hold a verified address for it". An unverified
        # channel is not a preference failure, it is a missing address.
        if self.identities is not None:
            available = self.identities.channels_for(note.user_id)
        else:
            available = {
                PrefChannel(name) for name in self.channels
                if name in set(PrefChannel)
            }

        chosen, suppressed = prefs.routes(
            note.trigger_type, note.severity, available,
        )
        return (
            {c.value for c in chosen},
            {c.value: reason for c, reason in suppressed.items()},
        )

    async def dispatch(self, note: Notification, now_ist=None) -> dict[str, str]:
        """Fan out to every channel independently. Returns {channel: status}."""
        from datetime import datetime

        now_ist = now_ist or datetime.now(IST)
        results: dict[str, str] = {}

        routing = self._user_routing(note)

        async def one(name: str, channel: Channel) -> None:
            if routing is not None:
                chosen, suppressed = routing
                if name not in chosen:
                    reason = suppressed.get(name, "not selected by the user")
                    results[name] = "suppressed"
                    await self.store.record_delivery(
                        note.id, name, "suppressed", reason=reason
                    )
                    return

            allowed, reason = self.prefs[name].allows(note, now_ist)
            if not allowed:
                results[name] = "suppressed"
                await self.store.record_delivery(note.id, name, "suppressed", reason=reason)
                return

            await self.store.record_delivery(note.id, name, "queued")
            attempts = self.max_attempts if note.severity == "CRITICAL" else 1
            last_error = None

            for attempt in range(attempts):
                try:
                    await channel.send(note)
                    results[name] = "delivered"
                    await self.store.record_delivery(note.id, name, "delivered")
                    return
                except Exception as exc:
                    last_error = str(exc)
                    log.warning("channel %s attempt %d failed: %s", name, attempt + 1, exc)
                    if attempt < attempts - 1:
                        await asyncio.sleep(self.base_backoff * (2**attempt))

            results[name] = "failed"
            await self.store.record_delivery(note.id, name, "failed", error=last_error)
            if note.severity == "CRITICAL":
                self.dead_letter.append(
                    {"notification_id": note.id, "channel": name, "error": last_error}
                )
                log.error("CRITICAL alert %s undeliverable on %s: %s", note.id, name, last_error)

        # gather, never let one channel's failure cancel another
        await asyncio.gather(
            *(one(n, c) for n, c in self.channels.items()), return_exceptions=True
        )
        return results
