"""Row-level security as the application actually uses it (GAPS DB-13).

`002_constraints.sql` enabled RLS on `positions` and `notifications` and the
register called it DONE. It was inert twice over: nothing ever set the session
variable the policies read, and the app's role owns those tables, so
`ENABLE ROW LEVEL SECURITY` alone does not apply to it. Worse, a Postgres
*superuser* bypasses RLS unconditionally - and the compose stack connects as one.

The Postgres tests need a live, migrated database and are opt-in like the rest of
the Postgres suite (`ALPHADESK_TEST_POSTGRES=1 DATABASE_URL=...`). They run as a
freshly created NON-superuser that owns the two tables, which is the only setup
in which RLS can be observed at all.
"""

from __future__ import annotations

import ast
import asyncio
import os
import pathlib
import re
import uuid
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

import pytest

from alphadesk.data.store import PostgresStore
from alphadesk.domain.types import Notification, Position

STORE_SOURCE = pathlib.Path(__file__).resolve().parents[1] / "alphadesk" / "data" / "store.py"
PROBE_ROLE, PROBE_PASSWORD = "ad_rls_probe", "probe-only-password"


# ------------------------------------------------------------------ structural


def test_no_query_on_a_protected_table_bypasses_the_scoped_connection():
    """The failure this prevents: a new store method runs `SELECT * FROM
    positions` on a bare pooled connection. Under a non-superuser role with RLS
    forced it silently returns nothing - an outage that reads as 'no positions'."""
    tree = ast.parse(STORE_SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PostgresStore")
    protected = re.compile(
        r"(FROM|INTO|UPDATE)\s+(positions|notifications)\b|FROM\s+\{table\}", re.I
    )

    offenders = []
    for fn in (n for n in cls.body if isinstance(n, ast.AsyncFunctionDef)):
        source = ast.get_source_segment(STORE_SOURCE.read_text(encoding="utf-8"), fn) or ""
        if protected.search(source) and "_scoped(" not in source:
            offenders.append(fn.name)

    assert not offenders, f"queries on RLS-protected tables outside _scoped(): {offenders}"


# --------------------------------------------------------------------- postgres


def _requested() -> bool:
    return os.environ.get("ALPHADESK_TEST_POSTGRES", "").lower() in {"1", "true", "yes"}


def _probe_dsn(admin_dsn: str) -> str:
    parts = urlsplit(admin_dsn)
    host = parts.hostname or "localhost"
    netloc = f"{PROBE_ROLE}:{PROBE_PASSWORD}@{host}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


@pytest.fixture(scope="module")
def dsns():
    """(admin_dsn, probe_dsn), with the probe made owner of the protected tables."""
    admin = os.environ.get("DATABASE_URL")
    if not (_requested() and admin):
        pytest.skip("Postgres not requested - RLS path not exercised")

    async def setup() -> None:
        import asyncpg

        c = await asyncpg.connect(admin)
        try:
            await c.execute(
                f"DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='{PROBE_ROLE}') "
                f"THEN CREATE ROLE {PROBE_ROLE} LOGIN PASSWORD '{PROBE_PASSWORD}' "
                f"NOSUPERUSER NOBYPASSRLS; END IF; END $$"
            )
            for table in ("positions", "notifications"):
                await c.execute(f"ALTER TABLE {table} OWNER TO {PROBE_ROLE}")
            await c.execute(f"GRANT ALL ON ALL TABLES IN SCHEMA public TO {PROBE_ROLE}")
            await c.execute("TRUNCATE positions, notifications CASCADE")
        finally:
            await c.close()

    try:
        asyncio.run(setup())
    except Exception as exc:
        pytest.skip(f"cannot prepare a non-superuser role ({exc})")
    return admin, _probe_dsn(admin)


async def _user(admin_dsn: str) -> str:
    import asyncpg

    uid = uuid.uuid4()
    c = await asyncpg.connect(admin_dsn)
    try:
        await c.execute(
            "INSERT INTO users (id, email) VALUES ($1, $2)", uid, f"{uid}@example.test"
        )
    finally:
        await c.close()
    return str(uid)


@pytest.fixture
async def desk(dsns):
    admin, probe = dsns
    store = PostgresStore(probe)
    await store.connect()
    a, b = await _user(admin), await _user(admin)
    yield store, a, b
    await store.close()


def _position(user_id: str, symbol: str) -> Position:
    return Position(id=str(uuid.uuid4()), user_id=user_id, symbol=symbol, qty=10,
                    avg_price=100.0, opened_at=datetime.now(timezone.utc))


def _note(user_id: str | None, title: str) -> Notification:
    return Notification(id=str(uuid.uuid4()), user_id=user_id, symbol="TCS",
                        trigger_type="t", severity="LOW", title=title, body="b",
                        created_at=datetime.now(timezone.utc))


async def test_the_store_knows_whether_rls_can_apply_to_it(dsns):
    """A superuser bypasses RLS unconditionally, so the store must say so instead
    of letting a policy that cannot fire read as a control that is present."""
    admin, probe = dsns
    as_probe, as_admin = PostgresStore(probe), PostgresStore(admin)
    await as_probe.connect()
    await as_admin.connect()
    try:
        assert as_probe.rls_enforced is True
        # the scratch admin is a superuser; on a managed DB it may not be
        import asyncpg

        c = await asyncpg.connect(admin)
        try:
            is_super = await c.fetchval(
                "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user"
            )
        finally:
            await c.close()
        assert as_admin.rls_enforced is (not is_super)
    finally:
        await as_probe.close()
        await as_admin.close()


async def test_a_query_that_forgets_its_where_clause_still_returns_only_own_rows(desk):
    """The point of RLS: the second layer holds when the first is forgotten."""
    store, a, b = desk
    await store.add_position(_position(a, "TCS"))
    await store.add_position(_position(b, "INFY"))

    async with store.pool.acquire() as c, c.transaction():
        await c.execute("SELECT set_config('alphadesk.user_id', $1, true)", a)
        rows = await c.fetch("SELECT symbol FROM positions")     # no WHERE user_id
    assert [r["symbol"] for r in rows] == ["TCS"]


async def test_a_connection_that_sets_no_user_sees_nothing(desk):
    """Fail closed: a code path that forgets the session variable must get an
    empty answer, not the whole table."""
    store, a, _ = desk
    await store.add_position(_position(a, "TCS"))

    async with store.pool.acquire() as c:
        assert await c.fetch("SELECT 1 FROM positions") == []


async def test_a_user_cannot_write_a_row_for_someone_else(desk):
    store, a, b = desk
    async with store.pool.acquire() as c:
        with pytest.raises(Exception, match="row-level security"):
            async with c.transaction():
                await c.execute("SELECT set_config('alphadesk.user_id', $1, true)", a)
                await c.execute(
                    "INSERT INTO positions (id, user_id, symbol, qty, avg_price, opened_at,"
                    " status) VALUES ($1,$2,'X',1,1,now(),'open')", uuid.uuid4(), uuid.UUID(b),
                )


async def test_store_calls_are_scoped_to_the_user_they_name(desk):
    store, a, b = desk
    mine, theirs = _position(a, "TCS"), _position(b, "INFY")
    await store.add_position(mine)
    await store.add_position(theirs)

    assert {p.symbol for p in await store.get_positions(user_id=a)} == {"TCS"}
    assert await store.get_position(theirs.id, user_id=a) is None
    assert await store.remove_position(theirs.id, user_id=a) is False
    assert await store.get_position(theirs.id, user_id=b) is not None, "still open"


async def test_system_calls_that_name_no_user_still_see_the_whole_book(desk):
    """The health loop and corporate actions run for every user. Forcing RLS must
    not turn them into no-ops."""
    store, a, b = desk
    await store.add_position(_position(a, "TCS"))
    await store.add_position(_position(b, "INFY"))

    assert {p.symbol for p in await store.get_positions()} == {"TCS", "INFY"}


async def test_desk_wide_notices_stay_visible_and_personal_ones_do_not(desk):
    store, a, b = desk
    await store.save_notification(_note(None, "regime changed"), "k1", "h")
    mine, theirs = _note(a, "stop hit"), _note(b, "other's stop")
    await store.save_notification(mine, "k2", "h")
    await store.save_notification(theirs, "k3", "h")

    titles = {n.title for n in await store.get_notifications(unread_only=False, user_id=a)}
    assert titles == {"regime changed", "stop hit"}
    assert await store.mark_notification_read(theirs.id, user_id=a) is False


async def test_erasing_one_user_leaves_the_other_untouched(desk):
    store, a, b = desk
    await store.add_position(_position(a, "TCS"))
    await store.add_position(_position(b, "INFY"))

    await store.erase_user_data(a)

    assert await store.get_positions(user_id=a) == []
    assert {p.symbol for p in await store.get_positions(user_id=b)} == {"INFY"}
