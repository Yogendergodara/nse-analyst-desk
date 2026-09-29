"""Notification preferences, channel identities and digests (GAPS N-5 … N-12).

The dispatcher already handled per-channel independence, retries and quiet
hours. What was missing was everything around it: preferences lived in an
in-memory dataclass, channel addresses were never verified, digests did not
exist, and a CRITICAL alert that failed on every channel simply vanished.

Implemented here:

  N-5   per-user, per-trigger, per-channel preferences, persisted
  N-6   channel identities with double opt-in verification
  N-7   user-defined custom alert rules
  N-8   scheduled digests (pre-open, mid-session, post-close)
  N-9   bounce handling and dead-address retirement
  N-10  per-user timezone rather than a hard-coded Asia/Kolkata
  N-12  a CRITICAL alert undeliverable on every channel escalates
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import uuid
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from enum import StrEnum
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)


def _fire(coroutine) -> None:
    """Write through without making every caller async.

    These stores are mutated from sync request handlers. Scheduling the write
    keeps the call sites unchanged; when no loop is running (tests, the CLI) it
    is executed immediately so the write still happens rather than being
    silently dropped.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        try:
            asyncio.run(coroutine)
        except Exception as exc:
            log.warning("could not persist notification state (%s)", exc)
        return

    task = loop.create_task(coroutine)
    task.add_done_callback(_report_write)


def _report_write(task) -> None:
    """A dropped write must be logged, never swallowed."""
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        log.warning("could not persist notification state (%s)", error)


def _parse_time(value):
    if not value:
        return None
    if isinstance(value, str):
        return time(*[int(part) for part in value.split(":")[:3]])
    return value

SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
VERIFICATION_TTL = timedelta(hours=24)
MAX_BOUNCES = 3


class Channel(StrEnum):
    IN_APP = "in_app"
    WEB_PUSH = "web_push"
    EMAIL = "email"
    TELEGRAM = "telegram"


class DigestSlot(StrEnum):
    PRE_OPEN = "pre_open"          # 08:45 IST
    MID_SESSION = "mid_session"    # 12:30 IST
    POST_CLOSE = "post_close"      # 16:15 IST


DIGEST_TIMES = {
    DigestSlot.PRE_OPEN: time(8, 45),
    DigestSlot.MID_SESSION: time(12, 30),
    DigestSlot.POST_CLOSE: time(16, 15),
}


# ===========================================================================
# N-6: verified channel identities
# ===========================================================================


@dataclass
class ChannelIdentity:
    """An address only receives alerts once its owner has confirmed it.

    Without double opt-in, a typo silently sends someone else's portfolio
    alerts to a stranger.
    """

    id: str
    user_id: str
    channel: Channel
    identifier: str                       # email address, chat id, push endpoint
    push_keys: dict | None = None
    verification_token: str | None = None
    verification_expires: datetime | None = None
    verified_at: datetime | None = None
    revoked_at: datetime | None = None
    bounces: int = 0
    last_bounce_reason: str | None = None

    @property
    def usable(self) -> bool:
        return (
            self.verified_at is not None
            and self.revoked_at is None
            and self.bounces < MAX_BOUNCES
        )

    @property
    def status(self) -> str:
        if self.revoked_at:
            return "revoked"
        if self.bounces >= MAX_BOUNCES:
            return "retired_after_bounces"
        if self.verified_at:
            return "verified"
        return "pending_verification"


class IdentityStore:
    """In-memory working set, written through to `store` when one is attached.

    Kept in memory because the dispatcher looks identities up on every delivery;
    written through because a verified email address that vanishes on restart
    means the user silently stops receiving alerts.
    """

    def __init__(self, store=None) -> None:
        self.identities: dict[str, ChannelIdentity] = {}
        self._by_token: dict[str, str] = {}
        self.store = store

    async def load(self) -> int:
        """Rehydrate from the database. Never raises: a failure here must
        degrade to an empty working set, not stop the API from starting."""
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_channel_identities()
        except Exception as exc:
            log.warning("could not load channel identities (%s)", exc)
            return 0

        for row in rows:
            identity = ChannelIdentity(
                id=row["id"], user_id=row["user_id"],
                channel=Channel(row["channel"]), identifier=row["identifier"],
                push_keys=row.get("push_keys") or None,
                verified_at=row.get("verified_at"),
                revoked_at=row.get("revoked_at"),
                verification_token=row.get("verification_token"),
                verification_expires=row.get("verification_expires"),
            )
            self.identities[identity.id] = identity
            if identity.verification_token:
                self._by_token[identity.verification_token] = identity.id
        return len(rows)

    def _persist(self, identity: ChannelIdentity) -> None:
        if self.store is None:
            return
        _fire(self.store.save_channel_identity({
            "id": identity.id, "user_id": identity.user_id,
            "channel": str(identity.channel), "identifier": identity.identifier,
            "push_keys": identity.push_keys,
            "verified_at": identity.verified_at, "revoked_at": identity.revoked_at,
            "verification_token": identity.verification_token,
            "verification_expires": identity.verification_expires,
        }))

    def add(self, user_id: str, channel: Channel, identifier: str,
            push_keys: dict | None = None) -> ChannelIdentity:
        token = secrets.token_urlsafe(24)
        identity = ChannelIdentity(
            id=str(uuid.uuid4()), user_id=user_id, channel=channel,
            identifier=identifier, push_keys=push_keys, verification_token=token,
            verification_expires=datetime.now(timezone.utc) + VERIFICATION_TTL,
        )
        self.identities[identity.id] = identity
        self._by_token[token] = identity.id
        self._persist(identity)
        return identity

    def verify(self, token: str) -> ChannelIdentity:
        identity_id = self._by_token.pop(token, None)
        if identity_id is None:
            raise ValueError("invalid verification token")
        identity = self.identities[identity_id]
        if identity.verification_expires and identity.verification_expires < datetime.now(
            timezone.utc
        ):
            raise ValueError("verification token expired")
        identity.verified_at = datetime.now(timezone.utc)
        identity.verification_token = None
        self._persist(identity)
        return identity

    def revoke(self, identity_id: str) -> bool:
        identity = self.identities.get(identity_id)
        if identity is None:
            return False
        identity.revoked_at = datetime.now(timezone.utc)
        self._persist(identity)
        return True

    def record_bounce(self, identity_id: str, reason: str) -> ChannelIdentity | None:
        """N-9: a repeatedly bouncing address is retired, not retried forever."""
        identity = self.identities.get(identity_id)
        if identity is None:
            return None
        identity.bounces += 1
        identity.last_bounce_reason = reason
        if identity.bounces >= MAX_BOUNCES:
            log.warning(
                "retiring %s identity %s after %d bounces: %s",
                identity.channel.value, identity.identifier, identity.bounces, reason,
            )
        self._persist(identity)
        return identity

    def record_success(self, identity_id: str) -> None:
        identity = self.identities.get(identity_id)
        if identity:
            identity.bounces = 0          # a delivery clears the bounce history

    def for_user(self, user_id: str, usable_only: bool = True) -> list[ChannelIdentity]:
        return [
            i for i in self.identities.values()
            if i.user_id == user_id and (i.usable or not usable_only)
        ]

    def channels_for(self, user_id: str) -> set[Channel]:
        return {i.channel for i in self.for_user(user_id)}


# ===========================================================================
# N-5 / N-10: preferences
# ===========================================================================


@dataclass
class TriggerPreference:
    enabled: bool = True
    min_severity: str = "MEDIUM"
    channels: set[Channel] = field(default_factory=lambda: {Channel.IN_APP})


@dataclass
class UserPreferences:
    user_id: str
    timezone: str = "Asia/Kolkata"          # N-10: per user, not global
    quiet_start: time | None = time(22, 0)
    quiet_end: time | None = time(7, 0)
    max_per_hour: int = 20
    digests: set[DigestSlot] = field(default_factory=set)
    triggers: dict[str, TriggerPreference] = field(default_factory=dict)

    @property
    def tz(self) -> ZoneInfo:
        try:
            return ZoneInfo(self.timezone)
        except Exception:
            log.warning("unknown timezone %r for %s - using IST", self.timezone, self.user_id)
            return ZoneInfo("Asia/Kolkata")

    def local_now(self, now: datetime | None = None) -> datetime:
        return (now or datetime.now(timezone.utc)).astimezone(self.tz)

    def for_trigger(self, trigger: str) -> TriggerPreference:
        return self.triggers.get(trigger, TriggerPreference())

    def in_quiet_hours(self, now: datetime | None = None) -> bool:
        if not (self.quiet_start and self.quiet_end):
            return False
        local = self.local_now(now).time()
        if self.quiet_start < self.quiet_end:
            return self.quiet_start <= local < self.quiet_end
        return local >= self.quiet_start or local < self.quiet_end

    def routes(
        self, trigger: str, severity: str, available: set[Channel],
        now: datetime | None = None,
    ) -> tuple[set[Channel], dict[Channel, str]]:
        """Which channels should receive this, and why the others were skipped.

        Suppressions carry a reason so nothing is ever dropped silently.
        """
        pref = self.for_trigger(trigger)
        suppressed: dict[Channel, str] = {}

        if not pref.enabled:
            return set(), {c: "trigger disabled" for c in available}

        if SEVERITY_RANK[severity] < SEVERITY_RANK[pref.min_severity]:
            return set(), {c: f"below {pref.min_severity} floor" for c in available}

        chosen = set()
        quiet = self.in_quiet_hours(now)
        for channel in pref.channels:
            if channel not in available:
                suppressed[channel] = "no verified address for this channel"
            elif quiet and severity != "CRITICAL":
                suppressed[channel] = "quiet hours"
            else:
                chosen.add(channel)

        for channel in available - pref.channels:
            suppressed.setdefault(channel, "not selected for this trigger")

        return chosen, suppressed


class PreferenceStore:
    def __init__(self, store=None) -> None:
        self.preferences: dict[str, UserPreferences] = {}
        self.store = store

    async def load(self) -> int:
        """Rehydrate preferences. A restart silently re-enabling a trigger the
        user turned off is the failure this prevents."""
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_notification_prefs()
        except Exception as exc:
            log.warning("could not load notification preferences (%s)", exc)
            return 0

        for user_id, blob in rows.items():
            prefs = UserPreferences(user_id=user_id)
            prefs.timezone = blob.get("timezone", prefs.timezone)
            prefs.max_per_hour = int(blob.get("max_per_hour", prefs.max_per_hour))
            prefs.quiet_start = _parse_time(blob.get("quiet_hours_start"))
            prefs.quiet_end = _parse_time(blob.get("quiet_hours_end"))
            prefs.digests = {
                DigestSlot(d) for d in blob.get("digests", []) if d in set(DigestSlot)
            }
            for name, entry in (blob.get("triggers") or {}).items():
                prefs.triggers[name] = TriggerPreference(
                    enabled=bool(entry.get("enabled", True)),
                    min_severity=entry.get("min_severity", "MEDIUM"),
                    channels={
                        Channel(c) for c in entry.get("channels", [])
                        if c in set(Channel)
                    },
                )
            self.preferences[user_id] = prefs
        return len(rows)

    def _persist(self, user_id: str) -> None:
        if self.store is None:
            return
        _fire(self.store.save_notification_prefs(user_id, self._row(user_id)))

    def _row(self, user_id: str) -> dict:
        """The storage shape.

        Deliberately not `snapshot()`: that is the API shape, which nests quiet
        hours under one key for the UI's convenience. Storage wants them flat,
        one column each. Reusing the API shape here is what silently dropped
        quiet hours on the first attempt - they round-tripped as `None`, and
        nothing failed loudly.
        """
        prefs = self.get(user_id)
        return {
            "user_id": user_id,
            "timezone": prefs.timezone,
            "quiet_hours_start": str(prefs.quiet_start) if prefs.quiet_start else None,
            "quiet_hours_end": str(prefs.quiet_end) if prefs.quiet_end else None,
            "max_per_hour": prefs.max_per_hour,
            "digests": sorted(d.value for d in prefs.digests),
            "triggers": {
                name: {
                    "enabled": p.enabled,
                    "min_severity": p.min_severity,
                    "channels": sorted(c.value for c in p.channels),
                }
                for name, p in prefs.triggers.items()
            },
        }

    def get(self, user_id: str) -> UserPreferences:
        return self.preferences.setdefault(user_id, UserPreferences(user_id=user_id))

    def set_trigger(self, user_id: str, trigger: str, **kwargs) -> TriggerPreference:
        prefs = self.get(user_id)
        current = prefs.triggers.get(trigger, TriggerPreference())
        if "enabled" in kwargs:
            current.enabled = bool(kwargs["enabled"])
        if "min_severity" in kwargs and kwargs["min_severity"] in SEVERITY_RANK:
            current.min_severity = kwargs["min_severity"]
        if "channels" in kwargs:
            current.channels = {Channel(c) for c in kwargs["channels"]}
        prefs.triggers[trigger] = current
        self._persist(user_id)
        return current

    def snapshot(self, user_id: str) -> dict:
        prefs = self.get(user_id)
        return {
            "user_id": user_id,
            "timezone": prefs.timezone,
            "quiet_hours": (
                {"start": str(prefs.quiet_start), "end": str(prefs.quiet_end)}
                if prefs.quiet_start else None
            ),
            "max_per_hour": prefs.max_per_hour,
            "digests": sorted(d.value for d in prefs.digests),
            "triggers": {
                name: {
                    "enabled": p.enabled, "min_severity": p.min_severity,
                    "channels": sorted(c.value for c in p.channels),
                }
                for name, p in prefs.triggers.items()
            },
        }


# ===========================================================================
# N-7: custom alert rules
# ===========================================================================


class RuleType(StrEnum):
    PRICE_ABOVE = "price_above"
    PRICE_BELOW = "price_below"
    PCT_MOVE = "pct_move"
    VOLUME_SPIKE = "volume_spike"
    INDICATOR_CROSS = "indicator_cross"


@dataclass
class CustomRule:
    id: str
    user_id: str
    symbol: str
    rule_type: RuleType
    params: dict
    active: bool = True
    last_fired_at: datetime | None = None
    cooldown: timedelta = timedelta(hours=4)

    def ready(self, now: datetime | None = None) -> bool:
        if not self.active:
            return False
        if self.last_fired_at is None:
            return True
        return (now or datetime.now(timezone.utc)) - self.last_fired_at >= self.cooldown

    def evaluate(self, snapshot: dict) -> tuple[bool, str | None]:
        """`snapshot` carries ltp, change_pct, volume_ratio and any indicators."""
        p = self.params
        ltp = snapshot.get("ltp")

        if self.rule_type is RuleType.PRICE_ABOVE:
            level = float(p["level"])
            return (ltp > level, f"price {ltp:.2f} crossed above {level:.2f}") if ltp else (False, None)

        if self.rule_type is RuleType.PRICE_BELOW:
            level = float(p["level"])
            return (ltp < level, f"price {ltp:.2f} fell below {level:.2f}") if ltp else (False, None)

        if self.rule_type is RuleType.PCT_MOVE:
            threshold = float(p["pct"])
            move = float(snapshot.get("change_pct", 0.0))
            return abs(move) >= threshold, f"moved {move:+.2f}% (threshold {threshold}%)"

        if self.rule_type is RuleType.VOLUME_SPIKE:
            threshold = float(p.get("ratio", 2.0))
            ratio = float(snapshot.get("volume_ratio_20d", 1.0))
            return ratio >= threshold, f"volume {ratio:.1f}x average"

        if self.rule_type is RuleType.INDICATOR_CROSS:
            name, level = p["indicator"], float(p["level"])
            value = snapshot.get(name)
            if value is None:
                return False, None
            direction = p.get("direction", "above")
            crossed = value > level if direction == "above" else value < level
            return crossed, f"{name} at {value:.2f} crossed {direction} {level:.2f}"

        return False, None


class RuleStore:
    """Kept in memory because `evaluate` runs on every quote batch."""

    def __init__(self, store=None) -> None:
        self.rules: dict[str, CustomRule] = {}
        self.store = store

    async def load(self) -> int:
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_alert_rules()
        except Exception as exc:
            log.warning("could not load alert rules (%s)", exc)
            return 0

        for row in rows:
            if row["rule_type"] not in set(RuleType):
                log.warning("dropping rule %s: unknown type %s", row["id"], row["rule_type"])
                continue
            rule = CustomRule(
                id=row["id"], user_id=row["user_id"], symbol=row["symbol"],
                rule_type=RuleType(row["rule_type"]), params=row.get("params") or {},
            )
            if hasattr(rule, "enabled"):
                rule.enabled = bool(row.get("enabled", True))
            if row.get("last_fired") is not None and hasattr(rule, "last_fired"):
                rule.last_fired = row["last_fired"]
            self.rules[rule.id] = rule
        return len(self.rules)

    def _persist(self, rule: CustomRule) -> None:
        if self.store is None:
            return
        _fire(self.store.save_alert_rule({
            "id": rule.id, "user_id": rule.user_id, "symbol": rule.symbol,
            "rule_type": str(rule.rule_type), "params": rule.params,
            "enabled": getattr(rule, "enabled", True),
            "last_fired": getattr(rule, "last_fired", None),
        }))

    def add(self, user_id: str, symbol: str, rule_type: RuleType, params: dict) -> CustomRule:
        rule = CustomRule(id=str(uuid.uuid4()), user_id=user_id, symbol=symbol.upper(),
                          rule_type=rule_type, params=params)
        self.rules[rule.id] = rule
        self._persist(rule)
        return rule

    def remove(self, rule_id: str) -> bool:
        removed = self.rules.pop(rule_id, None)
        if removed is not None and self.store is not None:
            _fire(self.store.delete_alert_rule(rule_id))
        return removed is not None

    def for_user(self, user_id: str) -> list[CustomRule]:
        return [r for r in self.rules.values() if r.user_id == user_id]

    def evaluate(self, snapshots: dict[str, dict],
                 now: datetime | None = None) -> list[dict]:
        now = now or datetime.now(timezone.utc)
        fired = []
        for rule in self.rules.values():
            if not rule.ready(now):
                continue
            snapshot = snapshots.get(rule.symbol)
            if not snapshot:
                continue
            triggered, message = rule.evaluate(snapshot)
            if triggered:
                rule.last_fired_at = now
                fired.append({
                    "rule_id": rule.id, "user_id": rule.user_id, "symbol": rule.symbol,
                    "rule_type": rule.rule_type.value, "message": message,
                })
        return fired


# ===========================================================================
# N-8: digests
# ===========================================================================


def due_digest(prefs: UserPreferences, now: datetime | None = None,
               window_minutes: int = 10) -> DigestSlot | None:
    """Which digest, if any, is due for this user in their own timezone."""
    local = prefs.local_now(now)
    for slot in prefs.digests:
        target = DIGEST_TIMES[slot]
        scheduled = local.replace(hour=target.hour, minute=target.minute,
                                  second=0, microsecond=0)
        delta = (local - scheduled).total_seconds() / 60
        if 0 <= delta < window_minutes:
            return slot
    return None


def build_digest(slot: DigestSlot, notifications: list, picks: list | None = None) -> dict:
    """Collapse a window of suppressed and low-priority items into one message.

    This is where throttled alerts go, so nothing is lost - only batched.
    """
    by_severity: dict[str, list] = {}
    for note in notifications:
        by_severity.setdefault(note.severity, []).append(note)

    headline = {
        DigestSlot.PRE_OPEN: "Pre-open brief",
        DigestSlot.MID_SESSION: "Mid-session pulse",
        DigestSlot.POST_CLOSE: "Post-close wrap",
    }[slot]

    lines = []
    for severity in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
        items = by_severity.get(severity, [])
        if items:
            lines.append(f"{severity} ({len(items)}):")
            lines.extend(f"  - {n.title}" for n in items[:5])
            if len(items) > 5:
                lines.append(f"  ... and {len(items) - 5} more")

    if picks:
        lines.append(f"Top picks: {', '.join(p.symbol for p in picks[:5])}")

    return {
        "slot": slot.value,
        "title": headline,
        "body": "\n".join(lines) or "Nothing to report.",
        "count": len(notifications),
        "severity": "LOW",
    }


# ===========================================================================
# N-12: escalation
# ===========================================================================


@dataclass
class EscalationRecord:
    notification_id: str
    user_id: str
    severity: str
    attempted: list[str]
    at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    acknowledged: bool = False


class EscalationLog:
    """A CRITICAL alert that reached nobody must not simply disappear.

    Delivery is best-effort by nature — a phone can be off. What is not
    acceptable is the system believing it warned someone when it did not.
    """

    def __init__(self, store=None) -> None:
        self.records: list[EscalationRecord] = []
        self.store = store

    async def load(self) -> int:
        """Rehydrate at startup; an unreachable store degrades to empty, never raises."""
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_escalations()
        except Exception as exc:
            log.warning("could not load escalations (%s)", exc)
            return 0
        self.records = [
            EscalationRecord(
                notification_id=r["notification_id"], user_id=r["user_id"],
                severity=r["severity"], attempted=list(r.get("attempted") or []),
                at=r["at"], acknowledged=bool(r.get("acknowledged")),
            )
            for r in rows
        ]
        return len(self.records)

    def _persist(self, record: EscalationRecord) -> None:
        if self.store is None:
            return
        _fire(self.store.save_escalation({
            "notification_id": record.notification_id, "user_id": record.user_id,
            "severity": record.severity, "attempted": record.attempted,
            "at": record.at, "acknowledged": record.acknowledged,
        }))

    def record(self, notification_id: str, user_id: str, severity: str,
               attempted: list[str]) -> EscalationRecord | None:
        if severity != "CRITICAL":
            return None
        record = EscalationRecord(notification_id, user_id, severity, attempted)
        self.records.append(record)
        self._persist(record)
        log.error(
            "CRITICAL notification %s for %s undeliverable on every channel (%s) - "
            "escalated for operator attention",
            notification_id, user_id, ", ".join(attempted) or "none configured",
        )
        return record

    def acknowledge(self, notification_id: str) -> bool:
        for record in self.records:
            if record.notification_id == notification_id and not record.acknowledged:
                record.acknowledged = True
                self._persist(record)
                return True
        return False

    @property
    def outstanding(self) -> list[EscalationRecord]:
        return [r for r in self.records if not r.acknowledged]
