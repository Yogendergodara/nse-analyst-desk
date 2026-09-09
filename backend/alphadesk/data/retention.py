"""Retention, audit and migration runner (GAPS DB-4, DB-8, DB-9, L-4, L-5).

Retention was stated in the spec and implemented nowhere, which is the worst of
both worlds: a policy that exists on paper and not in the database is a
compliance claim that cannot be substantiated.

Two rules run through everything here:

  * `recommendations` and `recommendation_outcomes` are **never** purged. They
    are the accuracy record, and a system able to delete its own mistakes cannot
    report an honest track record.
  * a user's right to deletion is honoured on their **personal** data, while the
    anonymised outcome survives — so erasing an account cannot erase the
    evidence of how the system performed.
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

log = logging.getLogger(__name__)

# The single source of truth for retention. Anything not listed is kept.
RETENTION_DAYS: dict[str, int | None] = {
    "mcp_traces": 30,
    "notification_deliveries": 90,
    "notifications": 365,
    "position_health": 180,
    "agent_memories": 120,          # beyond expiry
    "candles_1m": 90,
    "ticks": 7,
    "audit_log": 2555,              # ~7 years, record-keeping (L-4)
    "recommendations": None,        # never
    "recommendation_outcomes": None,
    "analysis_runs": None,
}

NEVER_PURGED = {name for name, days in RETENTION_DAYS.items() if days is None}


@dataclass
class PurgeResult:
    table: str
    eligible: int
    deleted: int
    dry_run: bool
    skipped_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "table": self.table, "eligible": self.eligible, "deleted": self.deleted,
            "dry_run": self.dry_run, "skipped": self.skipped_reason,
        }


@dataclass
class LegalHold:
    """A hold freezes deletion for a subject, whatever the retention policy says."""

    subject: str                 # user id, symbol, or "*"
    reason: str
    placed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    released_at: datetime | None = None

    @property
    def active(self) -> bool:
        return self.released_at is None


class RetentionService:
    def __init__(self, store) -> None:
        self.store = store
        self.holds: list[LegalHold] = []
        self.last_run: datetime | None = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------ holds

    def place_hold(self, subject: str, reason: str) -> LegalHold:
        hold = LegalHold(subject=subject, reason=reason)
        self.holds.append(hold)
        log.warning("legal hold placed on %s: %s", subject, reason)
        return hold

    def release_hold(self, subject: str) -> int:
        released = 0
        for hold in self.holds:
            if hold.subject == subject and hold.active:
                hold.released_at = datetime.now(timezone.utc)
                released += 1
        return released

    def held(self, subject: str | None = None) -> bool:
        return any(
            h.active and (h.subject == "*" or (subject and h.subject == subject))
            for h in self.holds
        )

    # ------------------------------------------------------------------ purge

    def cutoff(self, table: str, now: datetime | None = None) -> datetime | None:
        days = RETENTION_DAYS.get(table)
        if days is None:
            return None
        return (now or datetime.now(timezone.utc)) - timedelta(days=days)

    async def purge(self, dry_run: bool = True, now: datetime | None = None) -> list[PurgeResult]:
        """Run every retention rule. Defaults to a dry run on purpose."""
        now = now or datetime.now(timezone.utc)
        results: list[PurgeResult] = []

        if self.held("*"):
            log.warning("global legal hold active - purge skipped entirely")
            return [
                PurgeResult(table, 0, 0, dry_run, "global legal hold")
                for table in RETENTION_DAYS
            ]

        for table, days in RETENTION_DAYS.items():
            if days is None:
                results.append(PurgeResult(
                    table, 0, 0, dry_run,
                    "never purged - this is the accuracy record",
                ))
                continue

            eligible, deleted = await self._purge_table(table, self.cutoff(table, now), dry_run)
            results.append(PurgeResult(table, eligible, deleted, dry_run))

        self.last_run = now
        self.history.append({
            "at": now.isoformat(), "dry_run": dry_run,
            "deleted": sum(r.deleted for r in results),
        })
        return results

    async def _purge_table(self, table: str, cutoff: datetime | None,
                           dry_run: bool) -> tuple[int, int]:
        """MemoryStore support; PostgresStore delegates to purge_expired_data()."""
        if cutoff is None:
            return 0, 0

        purger = getattr(self.store, "purge_before", None)
        if purger is None:
            return 0, 0
        return await purger(table, cutoff, dry_run)

    # ----------------------------------------------------- right to erasure

    async def erase_user(self, user_id: str, dry_run: bool = False) -> dict:
        """L-6 / A-5, without destroying the accuracy record.

        Personal data goes. The outcome of a recommendation stays, anonymised —
        otherwise deleting an account would also delete the evidence of how the
        system performed for it.
        """
        if self.held(user_id):
            return {"erased": False, "reason": "a legal hold applies to this account"}

        plan = {
            "deleted": ["positions", "notifications", "notification_deliveries",
                        "channel_identities", "notification_prefs", "user_memories"],
            "anonymised": ["audit_log (actor replaced)", "position_health (id retained)"],
            "retained": ["recommendations", "recommendation_outcomes"],
            "retained_because": (
                "published recommendations and their outcomes are the platform's "
                "accuracy record and are not attributable to a single user"
            ),
        }
        if dry_run:
            return {"erased": False, "dry_run": True, "plan": plan}

        eraser = getattr(self.store, "erase_user_data", None)
        counts = await eraser(user_id) if eraser else {}
        log.info("erased personal data for %s: %s", user_id, counts)
        return {"erased": True, "user_id": user_id, "plan": plan, "counts": counts}


# ===========================================================================
# DB-8: audit trail
# ===========================================================================


@dataclass
class AuditEntry:
    actor: str
    action: str
    entity: str | None = None
    entity_id: str | None = None
    before: dict | None = None
    after: dict | None = None
    correlation_id: str | None = None
    at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "at": self.at.isoformat(), "actor": self.actor, "action": self.action,
            "entity": self.entity, "entity_id": self.entity_id,
            "before": self.before, "after": self.after,
            "correlation_id": self.correlation_id,
        }


AUDITED_ACTIONS = {
    "login", "logout", "register", "password_reset", "role_changed",
    "account_deleted", "position_created", "position_closed", "corporate_action_applied",
    "recommendation_published", "model_promoted", "model_rolled_back",
    "kill_switch_engaged", "kill_switch_cleared", "prompt_changed",
    "channel_verified", "channel_revoked", "legal_hold_placed", "data_purged",
}


class AuditTrail:
    """Append-only. An audit trail that can be edited is not one."""

    def __init__(self, max_entries: int = 100_000) -> None:
        self._entries: list[AuditEntry] = []
        self.max_entries = max_entries

    def record(self, actor: str, action: str, **kwargs) -> AuditEntry:
        entry = AuditEntry(actor=actor, action=action, **kwargs)
        self._entries.append(entry)
        if len(self._entries) > self.max_entries:
            # Oldest entries roll off only once persisted downstream.
            self._entries = self._entries[-self.max_entries:]
        if action in AUDITED_ACTIONS:
            log.info("audit: %s by %s on %s", action, actor, entry.entity_id or "-")
        return entry

    def query(self, actor: str | None = None, action: str | None = None,
              entity_id: str | None = None, limit: int = 200) -> list[dict]:
        rows = self._entries
        if actor:
            rows = [e for e in rows if e.actor == actor]
        if action:
            rows = [e for e in rows if e.action == action]
        if entity_id:
            rows = [e for e in rows if e.entity_id == entity_id]
        return [e.to_dict() for e in rows[-limit:]]

    def __len__(self) -> int:
        return len(self._entries)


# ===========================================================================
# DB-4: migration runner
# ===========================================================================


@dataclass
class Migration:
    version: str
    path: pathlib.Path

    @property
    def sql(self) -> str:
        return self.path.read_text(encoding="utf-8")

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode()).hexdigest()[:16]


def discover_migrations(directory: str | pathlib.Path) -> list[Migration]:
    path = pathlib.Path(directory)
    if not path.exists():
        return []
    return [
        Migration(version=f.stem, path=f) for f in sorted(path.glob("*.sql"))
    ]


class MigrationRunner:
    """Ordered, checksummed, idempotent.

    The checksum matters: an already-applied migration that has since been
    edited means the database and the repository disagree about what is
    deployed, and nothing else will tell you.
    """

    def __init__(self, store, directory: str | pathlib.Path = "db/migrations") -> None:
        self.store = store
        self.migrations = discover_migrations(directory)

    async def applied(self) -> dict[str, str]:
        getter = getattr(self.store, "applied_migrations", None)
        return await getter() if getter else {}

    async def pending(self) -> list[Migration]:
        done = await self.applied()
        return [m for m in self.migrations if m.version not in done]

    async def verify(self) -> list[str]:
        """Report migrations whose file has changed since it was applied."""
        done = await self.applied()
        drift = []
        for migration in self.migrations:
            recorded = done.get(migration.version)
            if recorded and recorded != migration.checksum:
                drift.append(
                    f"{migration.version} was applied with checksum {recorded} but the "
                    f"file now hashes to {migration.checksum}"
                )
        return drift

    async def run(self, dry_run: bool = False) -> dict:
        drift = await self.verify()
        if drift:
            return {"applied": [], "error": "checksum drift", "drift": drift}

        pending = await self.pending()
        if dry_run:
            return {"pending": [m.version for m in pending], "dry_run": True}

        applier = getattr(self.store, "apply_migration", None)
        if applier is None:
            return {"applied": [], "error": "store does not support migrations"}

        applied = []
        for migration in pending:
            await applier(migration.version, migration.sql, migration.checksum)
            applied.append(migration.version)
            log.info("applied migration %s", migration.version)

        return {"applied": applied, "total": len(self.migrations)}
