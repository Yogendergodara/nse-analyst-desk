"""Retention, audit and migration tests (GAPS DB-4, DB-8, DB-9, L-4, L-5).

The invariant everything here protects: **the accuracy record is never
deletable.** A system that can purge its own mistakes cannot report an honest
track record, and a right-to-erasure request must not become a way to do it.
"""

from __future__ import annotations

import pathlib
from datetime import datetime, timedelta, timezone


from alphadesk.data.retention import (
    NEVER_PURGED, RETENTION_DAYS, AuditTrail, MigrationRunner, RetentionService,
    discover_migrations,
)
from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import Notification


def _now():
    return datetime.now(timezone.utc)


async def _seeded_store() -> MemoryStore:
    store = MemoryStore()
    for i, age_days in enumerate([1, 45, 200, 500]):
        note = Notification(
            id=f"0000000{i}-0000-0000-0000-00000000000{i}", symbol="TCS",
            trigger_type="verdict_change", severity="HIGH", title=f"n{i}", body="b",
            created_at=_now() - timedelta(days=age_days),
        )
        await store.save_notification(note, dedup_key=f"k{i}", state_hash="s")
        store.notifications[note.id]["created_at"] = note.created_at
    return store


# ============================================================ policy


def test_the_accuracy_record_is_never_purgeable():
    """The single most important rule in this module."""
    assert RETENTION_DAYS["recommendations"] is None
    assert RETENTION_DAYS["recommendation_outcomes"] is None
    assert {"recommendations", "recommendation_outcomes"} <= NEVER_PURGED


def test_transient_data_has_a_finite_life():
    for table in ("mcp_traces", "notification_deliveries", "position_health"):
        assert RETENTION_DAYS[table] and RETENTION_DAYS[table] > 0


def test_the_audit_log_is_kept_for_years():
    """L-4: record-keeping outlives everything operational."""
    assert RETENTION_DAYS["audit_log"] > 365 * 5


# ============================================================ DB-9 purge


async def test_a_purge_defaults_to_a_dry_run():
    store = await _seeded_store()
    results = await RetentionService(store).purge()
    assert all(r.dry_run for r in results)
    assert len(store.notifications) == 4, "a dry run must delete nothing"


async def test_only_rows_past_the_cutoff_are_eligible():
    store = await _seeded_store()
    results = {r.table: r for r in await RetentionService(store).purge(dry_run=True)}
    # notifications live a year, so only the 500-day-old row is eligible
    assert results["notifications"].eligible == 1


async def test_a_real_purge_deletes_and_reports():
    store = await _seeded_store()
    results = {r.table: r for r in await RetentionService(store).purge(dry_run=False)}
    assert results["notifications"].deleted == 1
    assert len(store.notifications) == 3


async def test_recommendations_survive_every_purge():
    store = await _seeded_store()
    store.recommendations.append({"id": "r1", "symbol": "TCS", "created_at": _now() - timedelta(days=3000)})

    await RetentionService(store).purge(dry_run=False)
    assert len(store.recommendations) == 1, "the accuracy record is not purgeable"

    results = {r.table: r for r in await RetentionService(store).purge(dry_run=False)}
    assert "accuracy record" in results["recommendations"].skipped_reason


async def test_a_legal_hold_freezes_everything():
    store = await _seeded_store()
    service = RetentionService(store)
    service.place_hold("*", "regulatory enquiry")

    results = await service.purge(dry_run=False)
    assert all(r.deleted == 0 for r in results)
    assert all(r.skipped_reason == "global legal hold" for r in results)
    assert len(store.notifications) == 4


async def test_releasing_a_hold_allows_the_purge_to_resume():
    store = await _seeded_store()
    service = RetentionService(store)
    service.place_hold("*", "enquiry")
    service.release_hold("*")

    results = {r.table: r for r in await service.purge(dry_run=False)}
    assert results["notifications"].deleted == 1


def test_the_cutoff_matches_the_stated_policy():
    service = RetentionService(MemoryStore())
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    assert service.cutoff("mcp_traces", now) == now - timedelta(days=30)
    assert service.cutoff("recommendations", now) is None


# ============================================================ right to erasure


async def test_erasure_removes_personal_data_but_keeps_the_outcomes():
    """A deletion request must not become a way to erase the track record."""
    store = MemoryStore()
    store.recommendations.append({"id": "r1", "symbol": "TCS", "created_at": _now()})

    result = await RetentionService(store).erase_user("u1")
    assert result["erased"]
    assert "recommendations" in result["plan"]["retained"]
    assert len(store.recommendations) == 1


async def test_erasure_can_be_previewed():
    result = await RetentionService(MemoryStore()).erase_user("u1", dry_run=True)
    assert result["dry_run"] and not result["erased"]
    assert "positions" in result["plan"]["deleted"]


async def test_a_legal_hold_blocks_erasure():
    service = RetentionService(MemoryStore())
    service.place_hold("u1", "litigation")
    result = await service.erase_user("u1")
    assert not result["erased"] and "legal hold" in result["reason"]


# ============================================================ DB-8 audit


def test_actions_are_recorded_with_who_and_what():
    trail = AuditTrail()
    trail.record("ops@example.com", "role_changed", entity="user", entity_id="u1",
                 before={"role": "trader"}, after={"role": "admin"})

    entries = trail.query(action="role_changed")
    assert len(entries) == 1
    assert entries[0]["actor"] == "ops@example.com"
    assert entries[0]["before"]["role"] == "trader"


def test_the_trail_can_be_queried_by_actor_and_entity():
    trail = AuditTrail()
    trail.record("a@x.com", "login")
    trail.record("b@x.com", "login")
    trail.record("a@x.com", "position_created", entity_id="p1")

    assert len(trail.query(actor="a@x.com")) == 2
    assert len(trail.query(entity_id="p1")) == 1


def test_the_trail_is_bounded():
    trail = AuditTrail(max_entries=50)
    for i in range(100):
        trail.record("a", "login")
    assert len(trail) == 50


def test_there_is_no_way_to_edit_or_delete_an_entry():
    """An audit trail that can be edited is not one."""
    trail = AuditTrail()
    assert not [
        m for m in dir(trail)
        if m.startswith(("delete", "remove", "update", "edit", "clear"))
    ]


# ============================================================ DB-4 migrations


def test_migrations_are_discovered_in_order():
    migrations = discover_migrations(pathlib.Path(__file__).parents[1] / "db" / "migrations")
    versions = [m.version for m in migrations]
    assert versions == sorted(versions)
    for expected in ("001_init", "002_constraints", "003_notification_state"):
        assert expected in versions, f"{expected} was not discovered"


def test_a_migration_is_checksummed():
    migrations = discover_migrations(pathlib.Path(__file__).parents[1] / "db" / "migrations")
    assert all(len(m.checksum) == 16 for m in migrations)
    assert migrations[0].checksum != migrations[1].checksum


def test_a_missing_directory_yields_nothing():
    assert discover_migrations("does/not/exist") == []


async def test_pending_migrations_are_applied_once():
    store = MemoryStore()
    directory = pathlib.Path(__file__).parents[1] / "db" / "migrations"
    runner = MigrationRunner(store, directory)

    assert len(await runner.pending()) == len(runner.migrations)

    result = await runner.run()
    assert len(result["applied"]) == len(runner.migrations)
    assert await runner.pending() == [], "a second run applies nothing"


async def test_a_dry_run_reports_without_applying():
    directory = pathlib.Path(__file__).parents[1] / "db" / "migrations"
    store = MemoryStore()
    result = await MigrationRunner(store, directory).run(dry_run=True)
    assert result["dry_run"] and result["pending"]
    assert await store.applied_migrations() == {}


async def test_editing_an_applied_migration_is_detected():
    """The database and the repository must not silently disagree."""
    store = MemoryStore()
    directory = pathlib.Path(__file__).parents[1] / "db" / "migrations"
    runner = MigrationRunner(store, directory)
    await runner.run()

    # simulate the file changing after it was applied
    store._migrations["001_init"] = "tamperedchecksum"

    drift = await runner.verify()
    assert drift and "001_init" in drift[0]

    result = await runner.run()
    assert result["error"] == "checksum drift"
    assert result["applied"] == []


def test_the_constraints_migration_covers_the_gap_register():
    """Each of these exists because a specific DB-* gap called for it."""
    sql = (
        pathlib.Path(__file__).parents[1] / "db" / "migrations" / "002_constraints.sql"
    ).read_text(encoding="utf-8")

    assert "FOREIGN KEY" in sql                     # DB-1
    assert "CREATE INDEX" in sql                    # DB-2
    assert "add_retention_policy" in sql            # DB-3
    assert "schema_migrations" in sql               # DB-4
    assert "version INT NOT NULL DEFAULT 1" in sql  # DB-6
    assert "deleted_at" in sql                      # DB-7
    assert "audit_log" in sql                       # DB-8
    assert "purge_expired_data" in sql              # DB-9
    assert "refuse_recommendation_mutation" in sql  # DB-10
    assert "payload_schema_version" in sql          # DB-11
    assert "uq_reco_run_symbol" in sql              # DB-12
    assert "ROW LEVEL SECURITY" in sql              # DB-13


def test_the_migration_makes_recommendations_immutable():
    sql = (
        pathlib.Path(__file__).parents[1] / "db" / "migrations" / "002_constraints.sql"
    ).read_text(encoding="utf-8")
    assert "BEFORE UPDATE OR DELETE ON recommendations" in sql
    assert "immutable" in sql.lower()
