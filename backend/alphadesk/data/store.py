"""Persistence layer (spec P0).

One `Store` protocol with two implementations:

  MemoryStore    — zero dependencies, used for tests and for running without
                   infrastructure. Fully functional, not a stub.
  PostgresStore  — asyncpg against the TimescaleDB schema in db/migrations.

Both honour the same contract, and `tests/test_store.py` runs the identical
suite against whichever backends are reachable. The as-of rule (DI-1) lives
here rather than in callers: a query can never return a candle that had not
closed, or a news item published after, the run's decision time.
"""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from alphadesk.domain.types import (
    AgentVerdict,
    CycleResult,
    Notification,
    Position,
    PositionHealth,
)

log = logging.getLogger(__name__)


def _as_time(value):
    """Accept a `time`, an ISO string, or nothing."""
    if value in (None, ""):
        return None
    if isinstance(value, str):
        from datetime import time as _time

        return _time(*[int(part) for part in value.split(":")[:3]])
    return value


def _now() -> datetime:
    return datetime.now(timezone.utc)


@runtime_checkable
class Store(Protocol):
    kind: str

    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def healthy(self) -> bool: ...

    # ---- universe / market data
    async def upsert_scrips(self, rows: list[dict]) -> int: ...
    async def get_universe(self, limit: int | None = None) -> list[dict]: ...
    async def upsert_candles(self, symbol: str, tf: str, df: pd.DataFrame) -> int: ...
    async def get_candles(
        self, symbol: str, tf: str = "1d", days: int = 400, as_of: datetime | None = None
    ) -> pd.DataFrame: ...

    # ---- runs and decisions
    async def save_run(self, result: CycleResult) -> None: ...
    async def get_run(self, run_id: str) -> dict | None: ...
    async def latest_run(self) -> dict | None: ...
    async def save_agent_outputs(self, run_id: str, verdicts: list[AgentVerdict]) -> int: ...
    async def get_decisions(self, symbol: str, run_id: str | None = None) -> list[dict]: ...
    async def get_recommendations(
        self, symbol: str | None = None, since: datetime | None = None, limit: int = 200
    ) -> list[dict]: ...
    async def save_outcome(self, reco_id: str, bucket: str, payload: dict) -> None: ...
    async def get_outcomes(self, since: datetime | None = None) -> list[dict]: ...
    async def pending_outcome_checks(self, bucket: str, older_than: datetime) -> list[dict]: ...

    # ---- portfolio
    async def add_position(self, position: Position) -> Position: ...
    async def get_positions(
        self, include_paper: bool = True, user_id: str | None = None
    ) -> list[Position]: ...
    async def get_position(
        self, position_id: str, user_id: str | None = None
    ) -> Position | None: ...
    async def update_position(self, position_id: str, **fields: Any) -> bool: ...
    async def remove_position(
        self, position_id: str, user_id: str | None = None
    ) -> bool: ...
    async def save_position_health(self, healths: list[PositionHealth]) -> int: ...

    # ---- notifications
    async def save_notification(self, note: Notification, dedup_key: str, state_hash: str) -> None: ...
    async def get_notifications(
        self, unread_only: bool = True, limit: int = 50, user_id: str | None = None
    ) -> list[Notification]: ...
    async def mark_notification_read(
        self, note_id: str, user_id: str | None = None
    ) -> bool: ...
    async def record_delivery(
        self, notification_id: str, channel: str, status: str, reason: str | None = None,
        error: str | None = None,
    ) -> None: ...
    async def get_deliveries(self, notification_id: str | None = None) -> list[dict]: ...

    # ---- accounts
    async def save_user(self, user: dict) -> None: ...
    async def get_users(self) -> list[dict]: ...
    async def delete_user(self, user_id: str) -> bool: ...

    # ---- notification configuration (N-5, N-7)
    async def save_notification_prefs(self, user_id: str, prefs: dict) -> None: ...
    async def get_notification_prefs(self, user_id: str | None = None) -> dict[str, dict]: ...
    async def save_channel_identity(self, identity: dict) -> None: ...
    async def get_channel_identities(self, user_id: str | None = None) -> list[dict]: ...
    async def delete_channel_identity(self, identity_id: str) -> bool: ...
    async def save_alert_rule(self, rule: dict) -> None: ...
    async def get_alert_rules(self, user_id: str | None = None) -> list[dict]: ...
    async def delete_alert_rule(self, rule_id: str) -> bool: ...
    async def save_push_subscription(self, user_id: str, subscription: dict) -> None: ...
    async def get_push_subscriptions(self) -> dict[str, dict]: ...
    async def delete_push_subscription(self, user_id: str) -> None: ...
    async def save_escalation(self, row: dict) -> None: ...
    async def get_escalations(self) -> list[dict]: ...
    async def save_company_tag(self, row: dict) -> None: ...
    async def get_company_tags(self) -> list[dict]: ...
    async def save_company_facts(self, row: dict) -> None: ...
    async def get_company_facts(self) -> list[dict]: ...
    async def save_research_verdicts(self, rows: list[dict]) -> None: ...
    async def get_research_verdicts(self, since: datetime | None = None) -> list[dict]: ...

    # ---- agent memory / learned weights
    async def save_agent_accuracy(self, rows: list[dict]) -> int: ...
    async def get_agent_accuracy(self, regime: str | None = None) -> dict[str, dict]: ...
    async def write_memory(self, row: dict) -> str: ...
    async def recall(self, scope_key: str, agent: str, k: int = 5) -> list[dict]: ...
    async def supersede_memory(self, memory_id: str, replacement_id: str) -> bool: ...
    async def update_memory_confidence(self, memory_id: str, confidence: float) -> bool: ...
    async def expire_memories(self, now: datetime | None = None) -> int: ...

    # ---- retention, erasure and migrations
    async def purge_before(
        self, table: str, cutoff: datetime, dry_run: bool = True
    ) -> tuple[int, int]: ...
    async def erase_user_data(self, user_id: str) -> dict[str, int]: ...
    async def applied_migrations(self) -> dict[str, str]: ...
    async def apply_migration(self, version: str, sql: str, checksum: str) -> None: ...


# ===========================================================================
# In-memory implementation
# ===========================================================================


class MemoryStore:
    """Complete in-process implementation. The platform runs on this alone."""

    kind = "memory"

    def __init__(self) -> None:
        self.scrips: dict[str, dict] = {}
        self.candles: dict[tuple[str, str], pd.DataFrame] = {}
        self.runs: dict[str, dict] = {}
        self.run_order: list[str] = []
        self.agent_outputs: list[dict] = []
        self.escalations: dict[str, dict] = {}
        self.company_tags: dict[str, dict] = {}
        self.company_facts: dict[str, dict] = {}
        self.research_verdicts: list[dict] = []
        self.recommendations: list[dict] = []
        self.outcomes: dict[tuple[str, str], dict] = {}
        self.positions: dict[str, Position] = {}
        self.health_history: list[dict] = []
        self.notifications: dict[str, dict] = {}
        self.deliveries: list[dict] = []
        self.accuracy: dict[tuple[str, str], dict] = {}
        self.memories: dict[str, dict] = {}
        # Notification configuration. In the Postgres backend these are real
        # tables; here they are the same shape so the calling code is identical.
        self.users: dict[str, dict] = {}
        self.notification_prefs: dict[str, dict] = {}
        self.channel_identities: dict[str, dict] = {}
        self.alert_rules: dict[str, dict] = {}
        self.push_subscriptions: dict[str, dict] = {}

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def healthy(self) -> bool:
        return True

    # ---------------------------------------------------------------- market

    async def upsert_scrips(self, rows: list[dict]) -> int:
        for r in rows:
            self.scrips[r["symbol"]] = {**self.scrips.get(r["symbol"], {}), **r}
        return len(rows)

    async def get_universe(self, limit: int | None = None) -> list[dict]:
        rows = list(self.scrips.values())
        return rows[:limit] if limit else rows

    async def upsert_candles(self, symbol: str, tf: str, df: pd.DataFrame) -> int:
        key = (symbol, tf)
        if key in self.candles:
            merged = pd.concat([self.candles[key], df])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            self.candles[key] = merged
        else:
            self.candles[key] = df.sort_index()
        return len(df)

    async def get_candles(
        self, symbol: str, tf: str = "1d", days: int = 400, as_of: datetime | None = None
    ) -> pd.DataFrame:
        df = self.candles.get((symbol, tf))
        if df is None:
            return pd.DataFrame()
        if as_of is not None:
            from alphadesk.domain.constants import ensure_aware

            df = df[df.index <= ensure_aware(as_of)]      # DI-1, tz-normalised
        return df.tail(days).copy()

    # ---------------------------------------------------------------- runs

    async def save_run(self, result: CycleResult) -> None:
        first_save = result.run_id not in self.runs
        self.runs[result.run_id] = result.model_dump(mode="json")
        self.run_order.append(result.run_id)
        if first_save:
            for record in result.decision_audit:
                self.agent_outputs.append({"run_id": result.run_id, **record})
        for pick in result.picks:
            self.recommendations.append(
                {
                    "id": str(uuid.uuid4()),
                    "run_id": result.run_id,
                    "created_at": result.finished_at,
                    "regime": result.regime.value if result.regime else None,
                    **pick.model_dump(mode="json"),
                }
            )

    async def get_run(self, run_id: str) -> dict | None:
        return self.runs.get(run_id)

    async def latest_run(self) -> dict | None:
        return self.runs.get(self.run_order[-1]) if self.run_order else None

    async def save_agent_outputs(self, run_id: str, verdicts: list[AgentVerdict]) -> int:
        for v in verdicts:
            self.agent_outputs.append({"run_id": run_id, **v.model_dump(mode="json")})
        return len(verdicts)

    async def get_decisions(self, symbol: str, run_id: str | None = None) -> list[dict]:
        rows = [r for r in self.agent_outputs
                if r.get("symbol") == symbol and r.get("evidence_hash")]
        if run_id is None and rows:
            run_id = rows[-1]["run_id"]          # appended in run order
        return sorted((r for r in rows if r["run_id"] == run_id), key=lambda r: r["agent"])

    async def get_recommendations(
        self, symbol: str | None = None, since: datetime | None = None, limit: int = 200
    ) -> list[dict]:
        rows = self.recommendations
        if symbol:
            rows = [r for r in rows if r["symbol"] == symbol]
        if since:
            rows = [r for r in rows if _as_dt(r["created_at"]) >= since]
        return sorted(rows, key=lambda r: _as_dt(r["created_at"]), reverse=True)[:limit]

    async def save_outcome(self, reco_id: str, bucket: str, payload: dict) -> None:
        self.outcomes[(reco_id, bucket)] = {
            "reco_id": reco_id, "horizon_bucket": bucket, "checked_at": _now(), **payload
        }

    async def get_outcomes(self, since: datetime | None = None) -> list[dict]:
        rows = list(self.outcomes.values())
        if since:
            rows = [r for r in rows if _as_dt(r["checked_at"]) >= since]
        return rows

    async def pending_outcome_checks(self, bucket: str, older_than: datetime) -> list[dict]:
        return [
            r
            for r in self.recommendations
            if _as_dt(r["created_at"]) <= older_than and (r["id"], bucket) not in self.outcomes
        ]

    # ---------------------------------------------------------------- portfolio

    async def add_position(self, position: Position) -> Position:
        self.positions[position.id] = position
        return position

    async def get_positions(
        self, include_paper: bool = True, user_id: str | None = None
    ) -> list[Position]:
        return [
            p for p in self.positions.values()
            if (include_paper or not p.paper)
            and (user_id is None or p.user_id == user_id)
        ]

    async def get_position(
        self, position_id: str, user_id: str | None = None
    ) -> Position | None:
        position = self.positions.get(position_id)
        if position is None:
            return None
        # An id belonging to someone else reads as "not found", never as
        # "forbidden": a 403 would confirm the position exists.
        if user_id is not None and position.user_id != user_id:
            return None
        return position

    async def update_position(self, position_id: str, **fields: Any) -> bool:
        pos = self.positions.get(position_id)
        if not pos:
            return False
        self.positions[position_id] = pos.model_copy(update=fields)
        return True

    async def remove_position(self, position_id: str, user_id: str | None = None) -> bool:
        position = self.positions.get(position_id)
        if position is None:
            return False
        if user_id is not None and position.user_id != user_id:
            return False
        return self.positions.pop(position_id, None) is not None

    async def save_position_health(self, healths: list[PositionHealth]) -> int:
        ts = _now()
        for h in healths:
            self.health_history.append({"ts": ts, **h.model_dump(mode="json")})
        return len(healths)

    # ------------------------------------------------------------- accounts

    async def save_user(self, user: dict) -> None:
        self.users[user["id"]] = dict(user)

    async def get_users(self) -> list[dict]:
        return [dict(u) for u in self.users.values()]

    async def delete_user(self, user_id: str) -> bool:
        return self.users.pop(user_id, None) is not None

    # ------------------------------------------------- notification config

    async def save_notification_prefs(self, user_id: str, prefs: dict) -> None:
        self.notification_prefs[user_id] = dict(prefs)

    async def get_notification_prefs(self, user_id: str | None = None) -> dict[str, dict]:
        if user_id is None:
            return {k: dict(v) for k, v in self.notification_prefs.items()}
        found = self.notification_prefs.get(user_id)
        return {user_id: dict(found)} if found else {}

    async def save_channel_identity(self, identity: dict) -> None:
        self.channel_identities[identity["id"]] = dict(identity)

    async def get_channel_identities(self, user_id: str | None = None) -> list[dict]:
        return [
            dict(v) for v in self.channel_identities.values()
            if user_id is None or v.get("user_id") == user_id
        ]

    async def delete_channel_identity(self, identity_id: str) -> bool:
        return self.channel_identities.pop(identity_id, None) is not None

    async def save_alert_rule(self, rule: dict) -> None:
        self.alert_rules[rule["id"]] = dict(rule)

    async def get_alert_rules(self, user_id: str | None = None) -> list[dict]:
        return [
            dict(v) for v in self.alert_rules.values()
            if user_id is None or v.get("user_id") == user_id
        ]

    async def delete_alert_rule(self, rule_id: str) -> bool:
        return self.alert_rules.pop(rule_id, None) is not None

    async def save_push_subscription(self, user_id: str, subscription: dict) -> None:
        self.push_subscriptions[user_id] = dict(subscription)

    async def get_push_subscriptions(self) -> dict[str, dict]:
        return {k: dict(v) for k, v in self.push_subscriptions.items()}

    async def delete_push_subscription(self, user_id: str) -> None:
        self.push_subscriptions.pop(user_id, None)

    async def save_escalation(self, row: dict) -> None:
        self.escalations[row["notification_id"]] = dict(row)

    async def save_company_tag(self, row: dict) -> None:
        self.company_tags[row["symbol"]] = dict(row)

    async def get_company_tags(self) -> list[dict]:
        return [dict(r) for r in self.company_tags.values()]

    async def save_company_facts(self, row: dict) -> None:
        self.company_facts[row["symbol"]] = dict(row)

    async def get_company_facts(self) -> list[dict]:
        return [dict(r) for r in self.company_facts.values()]

    async def save_research_verdicts(self, rows: list[dict]) -> None:
        self.research_verdicts.extend(dict(r) for r in rows)

    async def get_research_verdicts(self, since: datetime | None = None) -> list[dict]:
        rows = [dict(r) for r in self.research_verdicts]
        if since is not None:
            rows = [r for r in rows if _as_dt(r["decided_at"]) >= since]
        return rows

    async def get_escalations(self) -> list[dict]:
        return sorted((dict(r) for r in self.escalations.values()), key=lambda r: r["at"])

    # ---------------------------------------------------------------- notifications

    async def save_notification(self, note: Notification, dedup_key: str, state_hash: str) -> None:
        self.notifications[note.id] = {
            **note.model_dump(mode="json"), "dedup_key": dedup_key, "state_hash": state_hash,
            "read_at": None,
        }

    async def get_notifications(
        self, unread_only: bool = True, limit: int = 50, user_id: str | None = None
    ) -> list[Notification]:
        rows = list(self.notifications.values())
        if unread_only:
            rows = [r for r in rows if not r.get("read_at")]
        if user_id is not None:
            # Desk-wide notices carry no owner and reach everyone. A position
            # alert names the symbol and the size of the loss, so leaking one
            # leaks the holding behind it.
            rows = [r for r in rows if r.get("user_id") in (None, user_id)]
        rows.sort(key=lambda r: _as_dt(r["created_at"]), reverse=True)
        return [_to_notification(r) for r in rows[:limit]]

    async def mark_notification_read(self, note_id: str, user_id: str | None = None) -> bool:
        row = self.notifications.get(note_id)
        if not row:
            return False
        owner = row.get("user_id")
        # Desk-wide notices (owner None) are readable by anyone; a personal one
        # only by its recipient.
        if user_id is not None and owner is not None and owner != user_id:
            return False
        row["read_at"] = _now()
        row["read"] = True
        return True

    async def record_delivery(
        self, notification_id: str, channel: str, status: str, reason: str | None = None,
        error: str | None = None,
    ) -> None:
        self.deliveries.append(
            {
                "id": str(uuid.uuid4()), "notification_id": notification_id, "channel": channel,
                "status": status, "suppressed_reason": reason, "last_error": error,
                "queued_at": _now(),
                "sent_at": _now() if status in ("sent", "delivered") else None,
            }
        )

    async def get_deliveries(self, notification_id: str | None = None) -> list[dict]:
        if notification_id:
            return [d for d in self.deliveries if d["notification_id"] == notification_id]
        return list(self.deliveries)

    # ---------------------------------------------------------------- learning

    async def save_agent_accuracy(self, rows: list[dict]) -> int:
        for r in rows:
            self.accuracy[(r["agent"], r.get("regime", "all"))] = r
        return len(rows)

    async def get_agent_accuracy(self, regime: str | None = None) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for (agent, reg), row in self.accuracy.items():
            if regime is None or reg == regime:
                out[agent] = row
        return out

    async def write_memory(self, row: dict) -> str:
        mid = row.get("id") or str(uuid.uuid4())
        self.memories[mid] = {**row, "id": mid, "created_at": row.get("created_at") or _now()}
        return mid

    async def recall(self, scope_key: str, agent: str, k: int = 5) -> list[dict]:
        now = _now()
        rows = [
            m
            for m in self.memories.values()
            if m.get("scope_key") == scope_key
            and m.get("agent") in (agent, "all")
            and not m.get("superseded_by")
            and (m.get("expires_at") is None or _as_dt(m["expires_at"]) > now)
        ]
        rows.sort(key=lambda m: (m.get("confidence", 0), m.get("evidence_count", 0)), reverse=True)
        return rows[:k]

    async def supersede_memory(self, memory_id: str, replacement_id: str) -> bool:
        row = self.memories.get(memory_id)
        if not row:
            return False
        row["superseded_by"] = replacement_id
        return True

    async def update_memory_confidence(self, memory_id: str, confidence: float) -> bool:
        row = self.memories.get(memory_id)
        if not row:
            return False
        row["confidence"] = confidence
        return True

    async def expire_memories(self, now: datetime | None = None) -> int:
        now = now or _now()
        n = 0
        for m in self.memories.values():
            if m.get("expires_at") and _as_dt(m["expires_at"]) <= now and not m.get("expired"):
                m["expired"] = True
                n += 1
        return n

    # ---------------------------------------------------------------- retention

    _PURGEABLE = {
        "notifications": ("notifications", "created_at"),
        "notification_deliveries": ("deliveries", "queued_at"),
        "position_health": ("health_history", "ts"),
        "agent_memories": ("memories", "expires_at"),
    }

    async def purge_before(
        self, table: str, cutoff: datetime, dry_run: bool = True
    ) -> tuple[int, int]:
        """Never touches recommendations or outcomes - the accuracy record."""
        if table in ("recommendations", "recommendation_outcomes", "analysis_runs"):
            return 0, 0

        mapping = self._PURGEABLE.get(table)
        if mapping is None:
            return 0, 0
        attribute, field_name = mapping
        container = getattr(self, attribute)

        if isinstance(container, dict):
            stale = [
                key for key, row in container.items()
                if row.get(field_name) and _as_dt(row[field_name]) < cutoff
            ]
            if not dry_run:
                for key in stale:
                    container.pop(key, None)
            return len(stale), 0 if dry_run else len(stale)

        stale_rows = [
            row for row in container
            if row.get(field_name) and _as_dt(row[field_name]) < cutoff
        ]
        if not dry_run:
            setattr(self, attribute, [r for r in container if r not in stale_rows])
        return len(stale_rows), 0 if dry_run else len(stale_rows)

    async def erase_user_data(self, user_id: str) -> dict[str, int]:
        """Personal data goes; the anonymised accuracy record stays."""
        before_positions = len(self.positions)
        self.positions = {
            k: v for k, v in self.positions.items()
            if getattr(v, "user_id", user_id) != user_id
        }
        before_notes = len(self.notifications)
        self.notifications = {
            k: v for k, v in self.notifications.items() if v.get("user_id") != user_id
        }
        return {
            "positions": before_positions - len(self.positions),
            "notifications": before_notes - len(self.notifications),
            "recommendations_retained": len(self.recommendations),
        }

    async def applied_migrations(self) -> dict[str, str]:
        return dict(getattr(self, "_migrations", {}))

    async def apply_migration(self, version: str, sql: str, checksum: str) -> None:
        if not hasattr(self, "_migrations"):
            self._migrations = {}
        self._migrations[version] = checksum


# ===========================================================================
# Postgres implementation
# ===========================================================================


class PostgresStore:
    """asyncpg against db/migrations/001_init.sql."""

    kind = "postgres"

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.pool: Any = None
        # Whether row-level security can apply to the role we connected as. A
        # superuser (and any BYPASSRLS role) skips every policy unconditionally,
        # FORCE or not - the compose stack's POSTGRES_USER is one.
        self.rls_enforced: bool | None = None

    async def connect(self) -> None:
        import asyncpg

        self.pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=10, command_timeout=30)
        async with self.pool.acquire() as c:
            bypass = await c.fetchval(
                "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user"
            )
        self.rls_enforced = not bypass
        if bypass:
            log.warning(
                "connected to Postgres as a role that bypasses row-level security "
                "(superuser or BYPASSRLS): the DB-13 policies on positions and "
                "notifications are NOT in force. Per-user isolation rests on the "
                "application layer alone. Connect as a non-superuser role to enable them."
            )

    @contextlib.asynccontextmanager
    async def _scoped(self, user_id: str | None = None):
        """A connection inside a transaction with the RLS session variables set.

        `user_id` given: the policies confine every statement to that user, so a
        query that forgets its `WHERE user_id` still cannot read or write someone
        else's row. `user_id` None: the caller is deliberately system-wide (the
        health loop, corporate actions, the desk-wide notice) and runs as the
        `admin` role the policies name. Both are transaction-local (`is_local`),
        so nothing leaks to the next borrower of a pooled connection.

        Every query on `positions`/`notifications` must go through here - under a
        non-superuser role, a bare connection sees an empty table.
        """
        async with self.pool.acquire() as c:
            async with c.transaction():
                if user_id is not None:
                    await c.execute("SELECT set_config('alphadesk.user_id', $1, true)", str(user_id))
                else:
                    await c.execute("SELECT set_config('alphadesk.role', 'admin', true)")
                yield c

    async def close(self) -> None:
        if self.pool:
            await self.pool.close()
            self.pool = None

    async def healthy(self) -> bool:
        """Reachable *and* migrated.

        `SELECT 1` only proves the connection works. A fresh database answers it
        happily and then fails on the first real query, which is exactly what
        happened in a container: the app adopted an empty Postgres, passed its
        own health check, and died at startup on `relation "scrip_master" does
        not exist`. Checking for a core table turns that into an honest
        fallback to the in-process store.
        """
        if not self.pool:
            return False
        try:
            async with self.pool.acquire() as c:
                if await c.fetchval("SELECT 1") != 1:
                    return False
                return bool(await c.fetchval("SELECT to_regclass('public.scrip_master')"))
        except Exception:
            return False

    # ---------------------------------------------------------------- market

    async def upsert_scrips(self, rows: list[dict]) -> int:
        async with self.pool.acquire() as c:
            await c.executemany(
                """INSERT INTO scrip_master (symbol, isin, name, sector, updated_at)
                   VALUES ($1,$2,$3,$4, now())
                   ON CONFLICT (symbol) DO UPDATE
                     SET isin=EXCLUDED.isin, name=EXCLUDED.name,
                         sector=EXCLUDED.sector, updated_at=now()""",
                [(r["symbol"], r.get("isin"), r.get("name"), r.get("sector")) for r in rows],
            )
        return len(rows)

    async def get_universe(self, limit: int | None = None) -> list[dict]:
        q = "SELECT symbol, isin, name, sector FROM scrip_master WHERE status = 'active' ORDER BY symbol"
        if limit:
            q += f" LIMIT {int(limit)}"
        async with self.pool.acquire() as c:
            return [dict(r) for r in await c.fetch(q)]

    async def upsert_candles(self, symbol: str, tf: str, df: pd.DataFrame) -> int:
        payload = [
            (symbol, tf, ts.to_pydatetime(), float(r.open), float(r.high), float(r.low),
             float(r.close), float(r.close), int(r.volume), "adapter")
            for ts, r in df.iterrows()
        ]
        async with self.pool.acquire() as c:
            await c.executemany(
                """INSERT INTO candles
                     (symbol, tf, ts, open, high, low, close, adj_close, volume, source)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                   ON CONFLICT (symbol, tf, ts) DO UPDATE
                     SET close=EXCLUDED.close, high=EXCLUDED.high,
                         low=EXCLUDED.low, volume=EXCLUDED.volume""",
                payload,
            )
        return len(payload)

    async def get_candles(
        self, symbol: str, tf: str = "1d", days: int = 400, as_of: datetime | None = None
    ) -> pd.DataFrame:
        # DI-1: the as-of bound is applied in SQL, not by the caller.
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT ts, open, high, low, close, volume FROM candles
                   WHERE symbol=$1 AND tf=$2 AND ($3::timestamptz IS NULL OR ts <= $3)
                   ORDER BY ts DESC LIMIT $4""",
                symbol, tf, as_of, days,
            )
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(r) for r in rows]).sort_values("ts").set_index("ts")
        return df.astype({c: float for c in ["open", "high", "low", "close"]})

    # ---------------------------------------------------------------- runs

    async def save_run(self, result: CycleResult) -> None:
        async with self.pool.acquire() as c:
            async with c.transaction():
                inserted = await c.execute(
                    """INSERT INTO analysis_runs
                         (run_id, started_at, finished_at, universe, horizon, candidate_count,
                          market_regime, status, degraded, degraded_reason, stage_timings,
                          validator_rejection_rate)
                       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                       ON CONFLICT (run_id) DO NOTHING""",
                    uuid.UUID(result.run_id), result.started_at, result.finished_at,
                    "nifty500", result.picks[0].horizon if result.picks else "swing",
                    result.ranked, result.regime.value if result.regime else None,
                    "complete", result.degraded,
                    result.degraded_reason, json.dumps(result.stage_timings_ms),
                    float(result.agent_stats.get("validator_rejection_rate", 0)),
                )
                for pick in result.picks:
                    await c.execute(
                        """INSERT INTO recommendations
                             (id, run_id, symbol, rank, action, conviction, dispersion,
                              ml_probability, entry_low, entry_high, stop_loss, target1, target2,
                              risk_reward, horizon, suggested_qty, thesis, invalidation,
                              agent_breakdown, veto_reason, generated_by, regime, created_at,
                              features)
                           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,
                                   $17,$18,$19,$20,$21,$22,$23,$24)""",
                        uuid.uuid4(), uuid.UUID(result.run_id), pick.symbol, pick.rank,
                        pick.action.value, pick.conviction, pick.dispersion, pick.ml_probability,
                        pick.entry_low, pick.entry_high, pick.stop_loss, pick.target1,
                        pick.target2, pick.risk_reward, pick.horizon, pick.suggested_qty,
                        pick.thesis, pick.invalidation, json.dumps(pick.agent_breakdown),
                        pick.veto_reason, pick.generated_by, result.regime.value,
                        result.finished_at,
                        json.dumps(pick.features) if pick.features is not None else None,
                    )
                # Only on the first save of a run: the run insert is idempotent
                # (ON CONFLICT DO NOTHING), and re-saving must not duplicate audit rows.
                if inserted.endswith(" 1"):
                    await self._insert_decision_audit(c, result)

    async def _insert_decision_audit(self, c: Any, result: CycleResult) -> None:
        if not result.decision_audit:
            return
        await c.executemany(
            """INSERT INTO agent_outputs
                 (id, run_id, symbol, agent, score, confidence, stance, abstain,
                  payload, evidence, rejected_claims, latency_ms, model, agent_version,
                  source, payload_schema_version, evidence_hash, prompt_version,
                  prompt_checksum)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19)""",
            [
                (uuid.uuid4(), uuid.UUID(result.run_id), r["symbol"], r["agent"], r["score"],
                 r["confidence"], r["stance"], bool(r["verdict"].get("abstain", False)),
                 json.dumps(r["verdict"]), json.dumps(r["evidence"]),
                 json.dumps(r["verdict"].get("rejected_claims", [])),
                 int(r["verdict"].get("latency_ms", 0)), r["model"],
                 r["verdict"].get("agent_version", ""), r["source"], r["schema_version"],
                 r["evidence_hash"], r["prompt_version"], r["prompt_checksum"])
                for r in result.decision_audit
            ],
        )

    async def get_decisions(self, symbol: str, run_id: str | None = None) -> list[dict]:
        def _json(value: Any) -> Any:
            return json.loads(value) if isinstance(value, str) else value

        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT a.run_id, a.symbol, a.agent, a.score, a.confidence, a.stance,
                          a.source, a.model, a.evidence_hash, a.prompt_version,
                          a.prompt_checksum, a.payload_schema_version AS schema_version,
                          a.payload AS verdict, a.evidence
                   FROM agent_outputs a
                   WHERE a.symbol = $1 AND a.evidence_hash IS NOT NULL
                     AND a.run_id = COALESCE($2::uuid, (
                         SELECT b.run_id FROM agent_outputs b
                         JOIN analysis_runs r ON r.run_id = b.run_id
                         WHERE b.symbol = $1 AND b.evidence_hash IS NOT NULL
                         ORDER BY r.started_at DESC LIMIT 1))
                   ORDER BY a.agent""",
                symbol, uuid.UUID(run_id) if run_id else None,
            )
        return [
            {**dict(r), "run_id": str(r["run_id"]), "score": float(r["score"]),
             "verdict": _json(r["verdict"]), "evidence": _json(r["evidence"])}
            for r in rows
        ]

    async def get_run(self, run_id: str) -> dict | None:
        async with self.pool.acquire() as c:
            row = await c.fetchrow("SELECT * FROM analysis_runs WHERE run_id=$1", uuid.UUID(run_id))
        return dict(row) if row else None

    async def latest_run(self) -> dict | None:
        async with self.pool.acquire() as c:
            row = await c.fetchrow("SELECT * FROM analysis_runs ORDER BY started_at DESC LIMIT 1")
        return dict(row) if row else None

    async def save_agent_outputs(self, run_id: str, verdicts: list[AgentVerdict]) -> int:
        async with self.pool.acquire() as c:
            await c.executemany(
                """INSERT INTO agent_outputs
                     (id, run_id, symbol, agent, score, confidence, stance, abstain,
                      payload, rejected_claims, latency_ms, agent_version, source)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)""",
                [
                    (uuid.uuid4(), uuid.UUID(run_id), v.symbol, v.agent, v.score, v.confidence,
                     v.stance, v.abstain, json.dumps(v.model_dump(mode="json")),
                     json.dumps(v.rejected_claims), v.latency_ms, v.agent_version, v.source)
                    for v in verdicts
                ],
            )
        return len(verdicts)

    async def get_recommendations(
        self, symbol: str | None = None, since: datetime | None = None, limit: int = 200
    ) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT * FROM recommendations
                   WHERE ($1::text IS NULL OR symbol=$1)
                     AND ($2::timestamptz IS NULL OR created_at >= $2)
                   ORDER BY created_at DESC LIMIT $3""",
                symbol, since, limit,
            )
        return [dict(r) for r in rows]

    async def save_outcome(self, reco_id: str, bucket: str, payload: dict) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO recommendation_outcomes
                     (reco_id, horizon_bucket, checked_at, price, pct_return, benchmark_return,
                      r_multiple, cost_adjusted_return, hit_target, hit_stop, correct)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                   ON CONFLICT (reco_id, horizon_bucket) DO UPDATE
                     SET checked_at=EXCLUDED.checked_at, price=EXCLUDED.price,
                         pct_return=EXCLUDED.pct_return, correct=EXCLUDED.correct""",
                uuid.UUID(reco_id), bucket, _now(), payload.get("price"),
                payload.get("pct_return"), payload.get("benchmark_return"),
                payload.get("r_multiple"), payload.get("cost_adjusted_return"),
                payload.get("hit_target"), payload.get("hit_stop"), payload.get("correct"),
            )

    async def get_outcomes(self, since: datetime | None = None) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT o.*, r.symbol, r.action, r.conviction, r.agent_breakdown, r.regime,
                          r.created_at AS decided_at, r.features
                   FROM recommendation_outcomes o JOIN recommendations r ON r.id = o.reco_id
                   WHERE ($1::timestamptz IS NULL OR o.checked_at >= $1)""",
                since,
            )
        out = []
        for r in rows:
            row = dict(r)
            if isinstance(row.get("features"), str):
                row["features"] = json.loads(row["features"])
            out.append(row)
        return out

    async def pending_outcome_checks(self, bucket: str, older_than: datetime) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT r.* FROM recommendations r
                   LEFT JOIN recommendation_outcomes o
                     ON o.reco_id = r.id AND o.horizon_bucket = $1
                   WHERE r.created_at <= $2 AND o.reco_id IS NULL""",
                bucket, older_than,
            )
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- portfolio

    async def add_position(self, position: Position) -> Position:
        async with self._scoped(position.user_id) as c:
            await c.execute(
                """INSERT INTO positions
                     (id, user_id, symbol, qty, avg_price, opened_at,
                      stop_loss, target, paper, status)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,'open')""",
                uuid.UUID(position.id),
                uuid.UUID(position.user_id) if position.user_id else None,
                position.symbol, position.qty, position.avg_price,
                position.opened_at, position.stop_loss, position.target, position.paper,
            )
        return position

    @staticmethod
    def _position(r) -> Position:
        return Position(
            id=str(r["id"]),
            user_id=str(r["user_id"]) if r["user_id"] is not None else None,
            symbol=r["symbol"], qty=float(r["qty"]),
            avg_price=float(r["avg_price"]), opened_at=r["opened_at"],
            stop_loss=float(r["stop_loss"]) if r["stop_loss"] is not None else None,
            target=float(r["target"]) if r["target"] is not None else None,
            paper=bool(r["paper"]),
        )

    async def get_positions(
        self, include_paper: bool = True, user_id: str | None = None
    ) -> list[Position]:
        q = "SELECT * FROM positions WHERE status='open'"
        args: list = []
        if not include_paper:
            q += " AND paper = FALSE"
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            q += f" AND user_id = ${len(args)}"
        async with self._scoped(user_id) as c:
            rows = await c.fetch(q, *args)
        return [self._position(r) for r in rows]

    async def get_position(
        self, position_id: str, user_id: str | None = None
    ) -> Position | None:
        # A removed position is soft-closed (status), and must read as gone - the
        # in-memory store deletes it outright, and the two must agree.
        q = "SELECT * FROM positions WHERE id=$1 AND status='open'"
        args: list = [uuid.UUID(position_id)]
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            q += " AND user_id = $2"
        async with self._scoped(user_id) as c:
            r = await c.fetchrow(q, *args)
        return self._position(r) if r else None

    async def update_position(self, position_id: str, **fields: Any) -> bool:
        allowed = {"qty", "avg_price", "stop_loss", "target", "trailing_stop", "status",
                   "last_ca_applied"}
        sets, values = [], []
        for i, (k, v) in enumerate((f for f in fields.items() if f[0] in allowed), start=2):
            sets.append(f"{k} = ${i}")
            values.append(v)
        if not sets:
            return False
        async with self._scoped() as c:      # system-wide: no user is named here
            res = await c.execute(
                # SQL identifiers come from a fixed allow-list; values are bound parameters.
                f"UPDATE positions SET {', '.join(sets)} WHERE id = $1",  # nosec B608
                uuid.UUID(position_id), *values,
            )
        return res.endswith("1")

    async def remove_position(
        self, position_id: str, user_id: str | None = None
    ) -> bool:
        # A-3: without the user_id scope here, any authenticated caller could
        # close any other user's position by guessing/enumerating an id - the
        # route only relies on this returning False for "not yours" to answer
        # 404 rather than 403 (test_no_dead_modules.py / GAPS §0b).
        q = "UPDATE positions SET status='closed' WHERE id=$1"
        args: list = [uuid.UUID(position_id)]
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            q += " AND user_id = $2"
        async with self._scoped(user_id) as c:
            res = await c.execute(q, *args)
        return res.endswith("1")

    async def save_position_health(self, healths: list[PositionHealth]) -> int:
        ts = _now()
        async with self.pool.acquire() as c:
            await c.executemany(
                """INSERT INTO position_health
                     (position_id, ts, ltp, pnl_abs, pnl_pct, net_pnl_after_costs,
                      health_score, verdict, reason, drivers)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                   ON CONFLICT (position_id, ts) DO NOTHING""",
                [
                    (uuid.UUID(h.position_id), ts, h.ltp, h.pnl_abs, h.pnl_pct,
                     h.net_pnl_after_costs, h.health_score, h.verdict.value, h.reason,
                     json.dumps(h.drivers))
                    for h in healths
                ],
            )
        return len(healths)

    # ------------------------------------------------------------- accounts

    async def save_user(self, user: dict) -> None:
        """Upsert one account.

        Called on every mutation - registration, a failed login, a lockout, a
        profile edit - because the alternative is a counter that resets when the
        process does. A lockout held only in memory hands an attacker a fresh
        set of attempts on every restart, at exactly the moment it is meant to
        be holding.
        """
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO users
                     (id, email, password_hash, role, verified, risk_profile,
                      capital, timezone, llm_budget_usd, llm_spent_usd,
                      failed_logins, locked_until, deleted_at, created_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                   ON CONFLICT (id) DO UPDATE SET
                     email = EXCLUDED.email,
                     password_hash = EXCLUDED.password_hash,
                     role = EXCLUDED.role,
                     verified = EXCLUDED.verified,
                     risk_profile = EXCLUDED.risk_profile,
                     capital = EXCLUDED.capital,
                     timezone = EXCLUDED.timezone,
                     llm_budget_usd = EXCLUDED.llm_budget_usd,
                     llm_spent_usd = EXCLUDED.llm_spent_usd,
                     failed_logins = EXCLUDED.failed_logins,
                     locked_until = EXCLUDED.locked_until,
                     deleted_at = EXCLUDED.deleted_at""",
                uuid.UUID(user["id"]), user["email"], user.get("password_hash"),
                str(user.get("role", "trader")), bool(user.get("verified", False)),
                user.get("risk_profile", "moderate"),
                float(user.get("capital", 1_000_000.0)),
                user.get("timezone", "Asia/Kolkata"),
                float(user.get("llm_budget_usd", 10.0)),
                float(user.get("llm_spent_usd", 0.0)),
                int(user.get("failed_logins", 0)),
                _as_dt(user.get("locked_until")),
                _as_dt(user.get("deleted_at")),
                _as_dt(user.get("created_at")) or _now(),
            )

    async def get_users(self) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch("SELECT * FROM users")
        return [
            {
                "id": str(r["id"]), "email": r["email"],
                "password_hash": r["password_hash"], "role": r["role"],
                "verified": bool(r["verified"]),
                "risk_profile": r["risk_profile"],
                "capital": float(r["capital"]) if r["capital"] is not None else 1_000_000.0,
                "timezone": r["timezone"],
                "llm_budget_usd": float(r["llm_budget_usd"]),
                "llm_spent_usd": float(r["llm_spent_usd"]),
                "failed_logins": int(r["failed_logins"]),
                "locked_until": r["locked_until"],
                "deleted_at": r["deleted_at"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    async def delete_user(self, user_id: str) -> bool:
        async with self.pool.acquire() as c:
            res = await c.execute(
                "DELETE FROM users WHERE id=$1", uuid.UUID(user_id)
            )
        return res.endswith("1")

    # ------------------------------------------------- notification config

    async def save_notification_prefs(self, user_id: str, prefs: dict) -> None:
        """Upsert the per-user half of the preferences.

        The per-trigger half stays in `notification_prefs` from migration 001;
        quiet hours, timezone, rate cap and digest slots belong to the user, and
        storing them per trigger per channel means N copies that can disagree.
        """
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO user_notification_prefs
                     (user_id, timezone, quiet_hours_start, quiet_hours_end,
                      max_per_hour, digests, updated_at)
                   VALUES ($1,$2,$3,$4,$5,$6, now())
                   ON CONFLICT (user_id) DO UPDATE SET
                     timezone = EXCLUDED.timezone,
                     quiet_hours_start = EXCLUDED.quiet_hours_start,
                     quiet_hours_end = EXCLUDED.quiet_hours_end,
                     max_per_hour = EXCLUDED.max_per_hour,
                     digests = EXCLUDED.digests,
                     updated_at = now()""",
                uuid.UUID(user_id),
                prefs.get("timezone", "Asia/Kolkata"),
                _as_time(prefs.get("quiet_hours_start")),
                _as_time(prefs.get("quiet_hours_end")),
                int(prefs.get("max_per_hour", 20)),
                list(prefs.get("digests") or []),
            )

        for name, entry in (prefs.get("triggers") or {}).items():
            async with self.pool.acquire() as c:
                for channel in entry.get("channels") or ["in_app"]:
                    await c.execute(
                        """INSERT INTO notification_prefs
                             (user_id, trigger_type, channel, enabled, min_severity)
                           VALUES ($1,$2,$3,$4,$5)
                           ON CONFLICT (user_id, trigger_type, channel) DO UPDATE SET
                             enabled = EXCLUDED.enabled,
                             min_severity = EXCLUDED.min_severity""",
                        uuid.UUID(user_id), name, channel,
                        bool(entry.get("enabled", True)),
                        entry.get("min_severity", "MEDIUM"),
                    )

    async def get_notification_prefs(self, user_id: str | None = None) -> dict[str, dict]:
        args: list = []
        where = ""
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            where = " WHERE user_id = $1"

        async with self.pool.acquire() as c:
            # SQL identifiers come from a fixed allow-list; values are bound parameters.
            rows = await c.fetch("SELECT * FROM user_notification_prefs" + where, *args)  # nosec B608
            trigger_rows = await c.fetch(
                # SQL identifiers come from a fixed allow-list; values are bound parameters.
                "SELECT * FROM notification_prefs" + where, *args  # nosec B608
            )

        out: dict[str, dict] = {}
        for r in rows:
            out[str(r["user_id"])] = {
                "timezone": r["timezone"],
                "quiet_hours_start": (
                    str(r["quiet_hours_start"]) if r["quiet_hours_start"] else None
                ),
                "quiet_hours_end": (
                    str(r["quiet_hours_end"]) if r["quiet_hours_end"] else None
                ),
                "max_per_hour": int(r["max_per_hour"]),
                "digests": list(r["digests"] or []),
                "triggers": {},
            }

        for r in trigger_rows:
            entry = out.setdefault(str(r["user_id"]), {"triggers": {}})
            trigger = entry.setdefault("triggers", {}).setdefault(
                r["trigger_type"],
                {
                    "enabled": bool(r["enabled"]),
                    "min_severity": r["min_severity"],
                    "channels": [],
                },
            )
            trigger["channels"].append(r["channel"])

        return out

    async def save_channel_identity(self, identity: dict) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO channel_identities
                     (id, user_id, channel, identifier, push_keys, verified_at,
                      revoked_at, verification_token, verification_expires)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                   ON CONFLICT (id) DO UPDATE SET
                     verified_at = EXCLUDED.verified_at,
                     revoked_at = EXCLUDED.revoked_at,
                     verification_token = EXCLUDED.verification_token,
                     verification_expires = EXCLUDED.verification_expires""",
                uuid.UUID(identity["id"]), uuid.UUID(identity["user_id"]),
                identity["channel"], identity["identifier"],
                json.dumps(identity.get("push_keys") or {}),
                _as_dt(identity.get("verified_at")),
                _as_dt(identity.get("revoked_at")),
                identity.get("verification_token"),
                _as_dt(identity.get("verification_expires")),
            )

    async def get_channel_identities(self, user_id: str | None = None) -> list[dict]:
        q = "SELECT * FROM channel_identities"
        args: list = []
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            q += " WHERE user_id = $1"
        async with self.pool.acquire() as c:
            rows = await c.fetch(q, *args)
        return [
            {
                "id": str(r["id"]), "user_id": str(r["user_id"]),
                "channel": r["channel"], "identifier": r["identifier"],
                "push_keys": json.loads(r["push_keys"]) if r["push_keys"] else {},
                "verified_at": r["verified_at"], "revoked_at": r["revoked_at"],
                "verification_token": r["verification_token"],
                "verification_expires": r["verification_expires"],
            }
            for r in rows
        ]

    async def delete_channel_identity(self, identity_id: str) -> bool:
        async with self.pool.acquire() as c:
            res = await c.execute(
                "DELETE FROM channel_identities WHERE id=$1", uuid.UUID(identity_id)
            )
        return res.endswith("1")

    async def save_alert_rule(self, rule: dict) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO alert_rules
                     (id, user_id, symbol, rule_type, params, enabled, last_fired)
                   VALUES ($1,$2,$3,$4,$5,$6,$7)
                   ON CONFLICT (id) DO UPDATE SET
                     params = EXCLUDED.params,
                     enabled = EXCLUDED.enabled,
                     last_fired = EXCLUDED.last_fired""",
                uuid.UUID(rule["id"]), uuid.UUID(rule["user_id"]),
                rule["symbol"], rule["rule_type"],
                json.dumps(rule.get("params") or {}),
                bool(rule.get("enabled", True)),
                _as_dt(rule.get("last_fired")),
            )

    async def get_alert_rules(self, user_id: str | None = None) -> list[dict]:
        q = "SELECT * FROM alert_rules"
        args: list = []
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            q += " WHERE user_id = $1"
        async with self.pool.acquire() as c:
            rows = await c.fetch(q, *args)
        return [
            {
                "id": str(r["id"]), "user_id": str(r["user_id"]),
                "symbol": r["symbol"], "rule_type": r["rule_type"],
                "params": json.loads(r["params"]) if r["params"] else {},
                "enabled": bool(r["enabled"]), "last_fired": r["last_fired"],
            }
            for r in rows
        ]

    async def delete_alert_rule(self, rule_id: str) -> bool:
        async with self.pool.acquire() as c:
            res = await c.execute(
                "DELETE FROM alert_rules WHERE id=$1", uuid.UUID(rule_id)
            )
        return res.endswith("1")

    async def save_push_subscription(self, user_id: str, subscription: dict) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO push_subscriptions (user_id, endpoint, keys, updated_at)
                   VALUES ($1,$2,$3, now())
                   ON CONFLICT (user_id) DO UPDATE SET
                     endpoint = EXCLUDED.endpoint,
                     keys = EXCLUDED.keys,
                     updated_at = now()""",
                uuid.UUID(user_id), subscription.get("endpoint", ""),
                json.dumps(subscription.get("keys") or {}),
            )

    async def get_push_subscriptions(self) -> dict[str, dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch("SELECT * FROM push_subscriptions")
        return {
            str(r["user_id"]): {
                "endpoint": r["endpoint"],
                "keys": json.loads(r["keys"]) if r["keys"] else {},
            }
            for r in rows
        }

    async def save_escalation(self, row: dict) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO escalations
                     (notification_id, user_id, severity, attempted, at, acknowledged)
                   VALUES ($1,$2,$3,$4,$5,$6)
                   ON CONFLICT (notification_id) DO UPDATE SET acknowledged = EXCLUDED.acknowledged""",
                row["notification_id"], row["user_id"], row["severity"],
                json.dumps(row["attempted"]), row["at"], bool(row["acknowledged"]),
            )

    async def save_company_tag(self, row: dict) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO company_tags (symbol, tags, quote, source, tagged_at)
                   VALUES ($1,$2,$3,$4,$5)
                   ON CONFLICT (symbol) DO UPDATE SET tags = EXCLUDED.tags,
                     quote = EXCLUDED.quote, source = EXCLUDED.source,
                     tagged_at = EXCLUDED.tagged_at""",
                row["symbol"], json.dumps(row["tags"]), row["quote"], row["source"],
                _as_dt(row["tagged_at"]) or _now(),
            )

    async def save_company_facts(self, row: dict) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO company_facts (symbol, founded_year, founded_year_quote, ownership,
                     ownership_parent, ownership_parent_country, ownership_quote, source, extracted_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                   ON CONFLICT (symbol) DO UPDATE SET founded_year = EXCLUDED.founded_year,
                     founded_year_quote = EXCLUDED.founded_year_quote,
                     ownership = EXCLUDED.ownership, ownership_parent = EXCLUDED.ownership_parent,
                     ownership_parent_country = EXCLUDED.ownership_parent_country,
                     ownership_quote = EXCLUDED.ownership_quote, source = EXCLUDED.source,
                     extracted_at = EXCLUDED.extracted_at""",
                row["symbol"], row.get("founded_year"), row.get("founded_year_quote"),
                row.get("ownership"), row.get("ownership_parent"),
                row.get("ownership_parent_country"), row.get("ownership_quote"),
                row.get("source", "business_summary"), _as_dt(row.get("extracted_at")) or _now(),
            )

    async def get_company_facts(self) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                "SELECT symbol, founded_year, founded_year_quote, ownership, ownership_parent, "
                "ownership_parent_country, ownership_quote, source, extracted_at FROM company_facts")
        return [dict(r) for r in rows]

    async def get_company_tags(self) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch("SELECT symbol, tags, quote, source, tagged_at FROM company_tags")
        return [
            {**dict(r), "tags": json.loads(r["tags"]) if isinstance(r["tags"], str) else r["tags"]}
            for r in rows
        ]

    async def save_research_verdicts(self, rows: list[dict]) -> None:
        if not rows:
            return
        async with self.pool.acquire() as c:
            await c.executemany(
                """INSERT INTO research_verdicts
                     (id, request_id, symbol, algo_rank, probability, action, verdict, summary,
                      concerns, uncited, model, prompt_version, reading, reading_text,
                      decided_at, cached, payload, profile_id, profile_score)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19)""",
                [
                    (uuid.uuid4(), r["request_id"], r["symbol"], r["algo_rank"], r["probability"],
                     r["action"], r["verdict"], r["summary"], json.dumps(r["concerns"]),
                     json.dumps(r["uncited"]), r["model"], r["prompt_version"], r["reading"],
                     r["reading_text"], _as_dt(r["decided_at"]), bool(r["cached"]),
                     json.dumps(r["payload"]) if r.get("payload") is not None else None,
                     r.get("profile_id"),
                     float(r["profile_score"]) if r.get("profile_score") is not None else None)
                    for r in rows
                ],
            )

    async def get_research_verdicts(self, since: datetime | None = None) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT request_id, symbol, algo_rank, probability, action, verdict, summary,
                          concerns, uncited, model, prompt_version, reading, reading_text,
                          decided_at, cached, payload, profile_id, profile_score
                   FROM research_verdicts
                   WHERE ($1::timestamptz IS NULL OR decided_at >= $1) ORDER BY decided_at""",
                since,
            )
        out = []
        for r in rows:
            row = dict(r)
            for key in ("concerns", "uncited", "payload"):
                if isinstance(row[key], str):
                    row[key] = json.loads(row[key])
            row["probability"] = float(row["probability"]) if row["probability"] is not None else None
            out.append(row)
        return out

    async def get_escalations(self) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                "SELECT notification_id, user_id, severity, attempted, at, acknowledged "
                "FROM escalations ORDER BY at"
            )
        return [
            {**dict(r), "attempted": json.loads(r["attempted"]) if isinstance(r["attempted"], str)
             else r["attempted"]}
            for r in rows
        ]

    async def delete_push_subscription(self, user_id: str) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                "DELETE FROM push_subscriptions WHERE user_id=$1", uuid.UUID(user_id)
            )

    # ---------------------------------------------------------------- notifications

    async def save_notification(self, note: Notification, dedup_key: str, state_hash: str) -> None:
        async with self._scoped(note.user_id) as c:
            await c.execute(
                """INSERT INTO notifications
                     (id, user_id, symbol, trigger_type, severity, title, body, payload,
                      dedup_key, state_hash, created_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)""",
                uuid.UUID(note.id),
                uuid.UUID(note.user_id) if note.user_id else None,
                note.symbol, note.trigger_type, note.severity, note.title,
                note.body, json.dumps(note.payload), dedup_key, state_hash, note.created_at,
            )

    async def get_notifications(
        self, unread_only: bool = True, limit: int = 50, user_id: str | None = None
    ) -> list[Notification]:
        clauses, args = [], []
        if unread_only:
            clauses.append("read_at IS NULL")
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            clauses.append(f"(user_id IS NULL OR user_id = ${len(args)})")

        q = "SELECT * FROM notifications"
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        args.append(limit)
        q += f" ORDER BY created_at DESC LIMIT ${len(args)}"

        async with self._scoped(user_id) as c:
            rows = await c.fetch(q, *args)
        return [
            Notification(
                id=str(r["id"]),
                user_id=str(r["user_id"]) if r["user_id"] is not None else None,
                symbol=r["symbol"], trigger_type=r["trigger_type"],
                severity=r["severity"], title=r["title"], body=r["body"],
                payload=json.loads(r["payload"]) if r["payload"] else {},
                created_at=r["created_at"], read=r["read_at"] is not None,
            )
            for r in rows
        ]

    async def mark_notification_read(self, note_id: str, user_id: str | None = None) -> bool:
        q = "UPDATE notifications SET read_at = now() WHERE id=$1"
        args: list = [uuid.UUID(note_id)]
        if user_id is not None:
            args.append(uuid.UUID(user_id))
            q += " AND (user_id IS NULL OR user_id = $2)"
        async with self._scoped(user_id) as c:
            res = await c.execute(q, *args)
        return res.endswith("1")

    async def record_delivery(
        self, notification_id: str, channel: str, status: str, reason: str | None = None,
        error: str | None = None,
    ) -> None:
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO notification_deliveries
                     (id, notification_id, channel, status, suppressed_reason, last_error,
                      queued_at, sent_at)
                   VALUES ($1,$2,$3,$4,$5,$6, now(), $7)""",
                uuid.uuid4(), uuid.UUID(notification_id), channel, status, reason, error,
                _now() if status in ("sent", "delivered") else None,
            )

    async def get_deliveries(self, notification_id: str | None = None) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT * FROM notification_deliveries
                   WHERE ($1::uuid IS NULL OR notification_id = $1)
                   ORDER BY queued_at DESC LIMIT 500""",
                uuid.UUID(notification_id) if notification_id else None,
            )
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- learning

    async def save_agent_accuracy(self, rows: list[dict]) -> int:
        async with self.pool.acquire() as c:
            await c.executemany(
                """INSERT INTO agent_accuracy
                     (agent, regime, sector, window_days, n, hit_rate, brier, avg_r, weight,
                      updated_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9, now())
                   ON CONFLICT (agent, regime, sector, window_days) DO UPDATE
                     SET n=EXCLUDED.n, hit_rate=EXCLUDED.hit_rate, brier=EXCLUDED.brier,
                         avg_r=EXCLUDED.avg_r, weight=EXCLUDED.weight, updated_at=now()""",
                [
                    (r["agent"], r.get("regime", "all"), r.get("sector", "all"),
                     r.get("window_days", 90), r.get("n", 0), r.get("hit_rate"), r.get("brier"),
                     r.get("avg_r"), r.get("weight"))
                    for r in rows
                ],
            )
        return len(rows)

    async def get_agent_accuracy(self, regime: str | None = None) -> dict[str, dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT * FROM agent_accuracy
                   WHERE ($1::text IS NULL OR regime = $1) AND sector = 'all'""",
                regime,
            )
        return {r["agent"]: dict(r) for r in rows}

    async def write_memory(self, row: dict) -> str:
        mid = row.get("id") or str(uuid.uuid4())
        # AG-12: which specific outcomes this belief rests on. The column has
        # existed since migration 001 (`supporting_run_ids UUID[]`) with
        # nothing ever writing to it.
        supporting = [uuid.UUID(str(x)) for x in (row.get("supporting_run_ids") or [])]
        async with self.pool.acquire() as c:
            await c.execute(
                """INSERT INTO agent_memories
                     (id, scope, scope_key, agent, memory_type, content, confidence,
                      evidence_count, created_at, last_confirmed_at, expires_at,
                      supporting_run_ids)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8, now(), $9, $10, $11)""",
                uuid.UUID(mid), row.get("scope", "symbol"), row["scope_key"], row["agent"],
                row["memory_type"], row["content"], row.get("confidence", 0.5),
                row.get("evidence_count", 1), row.get("last_confirmed_at"), row.get("expires_at"),
                supporting,
            )
        return mid

    async def recall(self, scope_key: str, agent: str, k: int = 5) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT * FROM agent_memories
                   WHERE scope_key=$1 AND agent = ANY($2::text[])
                     AND superseded_by IS NULL
                     AND (expires_at IS NULL OR expires_at > now())
                   ORDER BY confidence DESC, evidence_count DESC LIMIT $3""",
                scope_key, [agent, "all"], k,
            )
        return [dict(r) for r in rows]

    async def supersede_memory(self, memory_id: str, replacement_id: str) -> bool:
        async with self.pool.acquire() as c:
            res = await c.execute(
                "UPDATE agent_memories SET superseded_by=$2 WHERE id=$1",
                uuid.UUID(memory_id), uuid.UUID(replacement_id),
            )
        return res.endswith("1")

    async def update_memory_confidence(self, memory_id: str, confidence: float) -> bool:
        async with self.pool.acquire() as c:
            res = await c.execute(
                "UPDATE agent_memories SET confidence=$2 WHERE id=$1",
                uuid.UUID(memory_id), confidence,
            )
        return res.endswith("1")

    async def expire_memories(self, now: datetime | None = None) -> int:
        async with self.pool.acquire() as c:
            res = await c.execute(
                "UPDATE agent_memories SET superseded_by = id WHERE expires_at <= $1 "
                "AND superseded_by IS NULL",
                now or _now(),
            )
        return int(res.split()[-1]) if res.split()[-1].isdigit() else 0

    # ---------------------------------------------------------------- retention

    _TIME_COLUMN = {
        "mcp_traces": "ts", "notification_deliveries": "queued_at",
        "notifications": "created_at", "position_health": "ts",
        "agent_memories": "expires_at", "audit_log": "at",
    }

    async def purge_before(
        self, table: str, cutoff: datetime, dry_run: bool = True
    ) -> tuple[int, int]:
        column = self._TIME_COLUMN.get(table)
        if column is None:
            return 0, 0

        # Retention is a system job across every user; under forced RLS a bare
        # connection would count and delete nothing and report success.
        async with self._scoped() as c:
            eligible = await c.fetchval(
                # SQL identifiers come from a fixed allow-list; values are bound parameters.
                f"SELECT count(*) FROM {table} WHERE {column} < $1", cutoff  # nosec B608
            )
            if dry_run or not eligible:
                return int(eligible or 0), 0
            # SQL identifiers come from a fixed allow-list; values are bound parameters.
            result = await c.execute(f"DELETE FROM {table} WHERE {column} < $1", cutoff)  # nosec B608
        deleted = int(result.split()[-1]) if result.split()[-1].isdigit() else 0
        return int(eligible), deleted

    async def erase_user_data(self, user_id: str) -> dict[str, int]:
        counts = {}
        async with self._scoped(user_id) as c:
            for table in ("positions", "notifications", "channel_identities",
                          "notification_prefs", "user_memories"):
                result = await c.execute(
                    # SQL identifiers come from a fixed allow-list; values are bound parameters.
                    f"DELETE FROM {table} WHERE user_id = $1", uuid.UUID(user_id)  # nosec B608
                )
                counts[table] = (
                    int(result.split()[-1]) if result.split()[-1].isdigit() else 0
                )
            await c.execute(
                "UPDATE audit_log SET actor = 'erased' WHERE actor = $1", user_id
            )
        return counts

    async def applied_migrations(self) -> dict[str, str]:
        async with self.pool.acquire() as c:
            try:
                rows = await c.fetch("SELECT version, checksum FROM schema_migrations")
            except Exception:
                return {}
        return {r["version"]: r["checksum"] or "" for r in rows}

    async def apply_migration(self, version: str, sql: str, checksum: str) -> None:
        async with self.pool.acquire() as c:
            async with c.transaction():
                await c.execute(sql)
                await c.execute(
                    """INSERT INTO schema_migrations (version, checksum)
                       VALUES ($1, $2)
                       ON CONFLICT (version) DO UPDATE SET checksum = EXCLUDED.checksum""",
                    version, checksum,
                )


# ===========================================================================


def _as_dt(value: Any) -> datetime | None:
    """Coerce to an aware datetime. None stays None.

    The guard is not defensive padding: without it a null `locked_until`
    became the string "None" and every account write failed.
    """
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _to_notification(row: dict) -> Notification:
    return Notification(
        id=row["id"], symbol=row.get("symbol"), trigger_type=row["trigger_type"],
        severity=row["severity"], title=row["title"], body=row["body"],
        payload=row.get("payload") or {}, created_at=_as_dt(row["created_at"]),
        read=bool(row.get("read_at")),
    )


_store: Store | None = None


async def get_store(dsn: str | None = None, force_memory: bool = False) -> Store:
    """Postgres when reachable, memory otherwise. Degrading is a supported mode."""
    global _store
    if _store is not None:
        return _store

    if not force_memory and dsn:
        pg = PostgresStore(dsn)
        try:
            await pg.connect()
            if await pg.healthy():
                _store = pg
                return _store
            log.warning(
                "Postgres is reachable but the schema is missing - falling back "
                "to the in-process store. Run `alphadesk migrate` to apply it; "
                "until then nothing is persisted across a restart."
            )
            await pg.close()
        except Exception as exc:
            log.info("Postgres unavailable (%s) - using the in-process store", exc)

    _store = MemoryStore()
    return _store


def reset_store() -> None:
    global _store
    _store = None
