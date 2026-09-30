"""Store contract tests (P0).

Runs the same suite against every reachable backend. MemoryStore always runs;
PostgresStore runs when DATABASE_URL points at a live database, and is skipped
with a visible reason otherwise — so a green suite never implies the Postgres
path was exercised when it wasn't.

`test_sql_matches_schema` closes the gap that skipping leaves: it parses the
migration DDL and asserts every table and column PostgresStore references
actually exists. That catches the most common failure (a typo'd column) with no
database running.
"""

from __future__ import annotations

import os
import re
import pathlib
import uuid
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from alphadesk.data.store import MemoryStore, PostgresStore, Store
from alphadesk.domain.types import (
    Action, AgentVerdict, CycleResult, Notification, Position, PositionHealth,
    Recommendation, Regime, Verdict,
)

MIGRATIONS_DIR = pathlib.Path(__file__).resolve().parents[1] / "db" / "migrations"
MIGRATION = MIGRATIONS_DIR / "001_init.sql"      # kept for the parser tests


def _now():
    return datetime.now(timezone.utc)


async def _make_store(kind: str):
    if kind == "memory":
        return MemoryStore(), None
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        pytest.skip("DATABASE_URL not set - Postgres path not exercised")
    store = PostgresStore(dsn)
    try:
        await store.connect()
    except Exception as exc:
        pytest.skip(f"Postgres unreachable ({exc}) - path not exercised")
    if not await store.healthy():
        pytest.skip("Postgres unhealthy - path not exercised")
    return store, store


BACKENDS = ["memory", "postgres"]


# --------------------------------------------------------------------- contract


@pytest.mark.parametrize("kind", BACKENDS)
async def test_universe_roundtrip(kind):
    store, close = await _make_store(kind)
    try:
        await store.upsert_scrips(
            [{"symbol": "TCS", "name": "TCS", "sector": "IT", "isin": "INE1"},
             {"symbol": "INFY", "name": "Infosys", "sector": "IT", "isin": "INE2"}]
        )
        rows = await store.get_universe()
        assert {r["symbol"] for r in rows} >= {"TCS", "INFY"}
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_candles_respect_as_of(kind):
    """DI-1: a candle after the decision time must be invisible."""
    store, close = await _make_store(kind)
    try:
        idx = pd.DatetimeIndex(
            [datetime(2026, 1, d, tzinfo=timezone.utc) for d in range(1, 11)], name="ts"
        )
        df = pd.DataFrame(
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000},
            index=idx,
        )
        await store.upsert_candles("TCS", "1d", df)

        everything = await store.get_candles("TCS", "1d", days=100)
        assert len(everything) == 10

        cutoff = datetime(2026, 1, 5, tzinfo=timezone.utc)
        bounded = await store.get_candles("TCS", "1d", days=100, as_of=cutoff)
        assert len(bounded) == 5
        assert bounded.index.max() <= cutoff
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_run_and_recommendations_persist(kind):
    store, close = await _make_store(kind)
    try:
        pick = Recommendation(
            symbol="TCS", name="TCS", sector="IT", rank=1, action=Action.BUY, conviction=80,
            dispersion=5, ml_probability=0.7, entry_low=99, entry_high=101, stop_loss=95,
            target1=110, target2=120, risk_reward=2.2, suggested_qty=10, horizon="swing",
            thesis="t", invalidation="i",
        )
        result = CycleResult(
            run_id="11111111-1111-1111-1111-111111111111", started_at=_now(),
            finished_at=_now(), regime=Regime.NEUTRAL, universe_size=500, screened=50,
            ranked=15, picks=[pick],
        )
        await store.save_run(result)

        assert await store.get_run(result.run_id) is not None
        assert (await store.latest_run()) is not None
        recos = await store.get_recommendations(symbol="TCS")
        assert len(recos) == 1 and float(recos[0]["conviction"]) == 80
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_agent_outputs_persist(kind):
    store, close = await _make_store(kind)
    try:
        run_id = "22222222-2222-2222-2222-222222222222"
        await store.save_run(
            CycleResult(run_id=run_id, started_at=_now(), finished_at=_now(),
                        regime=Regime.NEUTRAL, universe_size=1, screened=1, ranked=1, picks=[])
        )
        n = await store.save_agent_outputs(
            run_id,
            [AgentVerdict(agent="technical", symbol="TCS", score=70, confidence=0.6)],
        )
        assert n == 1
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_position_lifecycle(kind):
    store, close = await _make_store(kind)
    try:
        pos = Position(
            id="33333333-3333-3333-3333-333333333333", symbol="TCS", qty=10, avg_price=100,
            opened_at=_now(), stop_loss=95, target=120,
        )
        await store.add_position(pos)
        assert len(await store.get_positions()) == 1
        assert (await store.get_position(pos.id)).symbol == "TCS"

        assert await store.update_position(pos.id, stop_loss=98.0)
        assert float((await store.get_position(pos.id)).stop_loss) == 98.0

        await store.save_position_health(
            [PositionHealth(
                position_id=pos.id, symbol="TCS", ltp=105, qty=10, avg_price=100, invested=1000,
                current_value=1050, pnl_abs=50, pnl_pct=5, net_pnl_after_costs=45,
                health_score=72, verdict=Verdict.HOLD, reason="ok", drivers={"a": 1.0},
                days_held=3,
            )]
        )

        assert await store.remove_position(pos.id)
        assert len(await store.get_positions()) == 0
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_remove_position_is_scoped_to_its_owner(kind):
    """The failure this test exists for: PostgresStore.remove_position() used
    to take only `position_id` - no `user_id` parameter at all, unlike
    `get_position()` right next to it. Every call from `PortfolioService.remove`
    passes `user_id` positionally, so this raised a bare TypeError against
    Postgres specifically (MemoryStore always had the parameter) - "Remove"
    silently failed (surfaced as a 500) for every position, on every user,
    every time, and a second user's id must not be able to remove it either."""
    store, close = await _make_store(kind)
    try:
        pos = Position(
            id="44444444-4444-4444-4444-444444444444", symbol="TCS", qty=10,
            avg_price=100, opened_at=_now(), user_id="55555555-5555-5555-5555-555555555555",
        )
        if kind == "postgres":
            # `positions.user_id` has a foreign key (002); the owner must exist.
            async with store.pool.acquire() as c:
                await c.execute(
                    "INSERT INTO users (id, email) VALUES ($1, 'owner@example.test') "
                    "ON CONFLICT DO NOTHING", uuid.UUID(pos.user_id),
                )
        await store.add_position(pos)

        other_user = "66666666-6666-6666-6666-666666666666"
        assert await store.remove_position(pos.id, user_id=other_user) is False
        assert await store.get_position(pos.id) is not None

        assert await store.remove_position(pos.id, user_id=pos.user_id) is True
        assert await store.get_position(pos.id, user_id=pos.user_id) is None
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_notification_and_delivery_tracking(kind):
    store, close = await _make_store(kind)
    try:
        note = Notification(
            id="44444444-4444-4444-4444-444444444444", symbol="TCS", trigger_type="stop_hit",
            severity="CRITICAL", title="stop", body="breached", created_at=_now(),
        )
        await store.save_notification(note, dedup_key="abc", state_hash="s1")

        unread = await store.get_notifications()
        assert len(unread) == 1 and unread[0].severity == "CRITICAL"

        await store.record_delivery(note.id, "in_app", "delivered")
        await store.record_delivery(note.id, "email", "failed", error="smtp down")
        deliveries = await store.get_deliveries(note.id)
        assert len(deliveries) == 2
        assert {d["channel"] for d in deliveries} == {"in_app", "email"}

        assert await store.mark_notification_read(note.id)
        assert len(await store.get_notifications(unread_only=True)) == 0
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_memory_recall_and_expiry(kind):
    store, close = await _make_store(kind)
    try:
        live = await store.write_memory({
            "scope": "symbol", "scope_key": "TCS", "agent": "technical",
            "memory_type": "episodic", "content": "breakout failed at 4100",
            "confidence": 0.8, "evidence_count": 3,
            "expires_at": _now() + timedelta(days=30),
        })
        await store.write_memory({
            "scope": "symbol", "scope_key": "TCS", "agent": "technical",
            "memory_type": "episodic", "content": "stale", "confidence": 0.9,
            "expires_at": _now() - timedelta(days=1),      # already expired
        })

        recalled = await store.recall("TCS", "technical")
        contents = [m["content"] for m in recalled]
        assert "breakout failed at 4100" in contents
        assert "stale" not in contents, "expired memory must not be recalled"

        replacement = await store.write_memory({
            "scope": "symbol", "scope_key": "TCS", "agent": "technical",
            "memory_type": "episodic", "content": "breakout now succeeds", "confidence": 0.85,
        })
        assert await store.supersede_memory(live, replacement)
        assert "breakout failed at 4100" not in [
            m["content"] for m in await store.recall("TCS", "technical")
        ]
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_agent_accuracy_roundtrip(kind):
    store, close = await _make_store(kind)
    try:
        await store.save_agent_accuracy(
            [{"agent": "technical", "regime": "risk_on", "sector": "all", "window_days": 90,
              "n": 120, "hit_rate": 0.58, "brier": 0.21, "avg_r": 0.4, "weight": 1.3}]
        )
        got = await store.get_agent_accuracy("risk_on")
        assert got["technical"]["n"] == 120
        assert float(got["technical"]["weight"]) == 1.3
    finally:
        if close:
            await close.close()


# --------------------------------------------------- static SQL/schema agreement


def _split_top_level(body: str) -> list[str]:
    """Split a CREATE TABLE body on commas that are not inside parentheses.

    Columns are frequently declared several per line (`open NUMERIC, high NUMERIC`),
    so splitting on newlines silently drops most of them.
    """
    parts, depth, current = [], 0, []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _schema() -> dict[str, set[str]]:
    """Parse the migrations into {table: {columns}}.

    The live schema is the UNION of every migration - reading only 001 would
    report a table added in 002 as unknown, which is exactly the false alarm
    that trains people to ignore this test.

    `ALTER TABLE ... ADD COLUMN` counts too. Reading only CREATE TABLE means a
    column added by a later migration reads as missing, which is the same false
    alarm one step further along.
    """
    sql = "\n".join(
        f.read_text(encoding="utf-8") for f in sorted(MIGRATIONS_DIR.glob("*.sql"))
    )
    # strip line comments so `-- DI-3: ...` cannot be read as a column
    sql = re.sub(r"--[^\n]*", "", sql)

    tables: dict[str, set[str]] = {}
    for match in re.finditer(
        r"CREATE TABLE IF NOT EXISTS (\w+)\s*\((.*?)\n\s*\);", sql, re.S | re.I
    ):
        name, body = match.group(1), match.group(2)
        cols: set[str] = set()
        for piece in _split_top_level(body):
            piece = piece.strip()
            if not piece:
                continue
            # Match constraint keywords on a word boundary: a bare prefix test
            # would swallow real columns such as `checked_at` (CHECK...).
            if re.match(
                r"(PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|CONSTRAINT|CHECK)\b",
                piece,
                re.I,
            ):
                continue
            token = piece.split()[0].strip('"')
            if token.isidentifier():
                cols.add(token.lower())
        tables[name.lower()] = cols

    for table, column in re.findall(
        r"ALTER TABLE (\w+)\s+ADD COLUMN(?:\s+IF NOT EXISTS)?\s+(\w+)", sql, re.I
    ):
        tables.setdefault(table.lower(), set()).add(column.lower())

    return tables


def test_schema_parser_reads_multi_column_lines():
    """Guards the parser itself - a lenient parser would make the next test vacuous."""
    schema = _schema()
    assert {"open", "high", "low", "close", "volume", "adj_close"} <= schema["candles"]
    assert "symbol" in schema["recommendations"] and "target2" in schema["recommendations"]
    # a column whose name merely starts with a constraint keyword is still a column
    assert "checked_at" in schema["recommendation_outcomes"]
    # ...and real constraints are still excluded
    assert "primary" not in schema["candles"]


def test_later_migrations_add_their_tables():
    """A regression guard: 002 introduced audit_log and schema_migrations."""
    schema = _schema()
    assert {"audit_log", "schema_migrations"} <= set(schema)
    assert "actor" in schema["audit_log"]
    assert "checksum" in schema["schema_migrations"]


def test_migration_parses_into_expected_tables():
    schema = _schema()
    required = {
        "candles", "scrip_master", "analysis_runs", "agent_outputs", "recommendations",
        "recommendation_outcomes", "agent_accuracy", "agent_memories", "positions",
        "position_health", "notifications", "notification_deliveries", "corporate_actions",
        "index_membership_history",
    }
    missing = required - set(schema)
    assert not missing, f"schema is missing tables: {sorted(missing)}"


def test_sql_matches_schema():
    """Every table and column PostgresStore touches must exist in the migration.

    This is what stands in for a live database here: it will not catch a
    semantic error, but it catches the typo class of bug without Postgres.
    """
    schema = _schema()
    assert "audit_log" in schema, "later migrations must be included in the schema"
    src = pathlib.Path(PostgresStore.__module__.replace(".", "/") + ".py")
    if not src.exists():
        src = pathlib.Path(__file__).resolve().parents[1] / "alphadesk" / "data" / "store.py"
    text = src.read_text(encoding="utf-8")

    problems: list[str] = []

    # tables referenced in FROM / INTO / UPDATE / JOIN
    for table in set(re.findall(r"(?:FROM|INTO|UPDATE|JOIN)\s+(\w+)", text)):
        if table.lower() in {"excluded", "set"} or table.lower().startswith("pg_"):
            continue            # SQL keywords and system catalogs (pg_roles) are not ours
        if table.lower() not in schema:
            problems.append(f"unknown table: {table}")

    # explicit INSERT column lists
    for table, cols in re.findall(r"INSERT INTO (\w+)\s*\n?\s*\(([^)]+)\)", text, re.S):
        known = schema.get(table.lower())
        if known is None:
            continue
        for col in (c.strip().lower() for c in cols.replace("\n", " ").split(",")):
            if col and col not in known:
                problems.append(f"{table}.{col} does not exist")

    assert not problems, "SQL/schema mismatch:\n  " + "\n  ".join(sorted(set(problems)))


def test_backends_implement_the_same_signature_as_the_protocol():
    """`PostgresStore.remove_position` used to be `(self, position_id)` - no
    `user_id` at all - while the `Store` protocol and `MemoryStore` both had
    `(self, position_id, user_id=None)`. Every caller passes `user_id`
    positionally, so this was a bare `TypeError` on every "remove a position"
    call against Postgres specifically, and the contract test above never
    caught it because it only ever called `remove_position(pos.id)` with one
    argument - the exact shape that happened to still work.

    A parameter mismatch like this needs no live database to catch, which is
    exactly why `test_sql_matches_schema` exists for the SQL half of the same
    problem; this is the other half."""
    import inspect

    proto_methods = [
        name for name, member in vars(Store).items()
        if not name.startswith("_") and callable(member)
    ]
    problems: list[str] = []

    for name in proto_methods:
        proto_params = list(inspect.signature(getattr(Store, name)).parameters)
        for impl in (MemoryStore, PostgresStore):
            method = getattr(impl, name, None)
            if method is None:
                problems.append(f"{impl.__name__}.{name} is missing entirely")
                continue
            impl_params = list(inspect.signature(method).parameters)
            if impl_params != proto_params:
                problems.append(
                    f"{impl.__name__}.{name}{impl_params} does not match "
                    f"Store.{name}{proto_params}"
                )

    assert not problems, "Store protocol drift:\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("kind", BACKENDS)
async def test_a_decision_audit_round_trips_through_save_run(kind):
    """AG-6: `agent_outputs` had no writer for the life of the schema. What an
    analyst saw must come back from the store exactly as it went in."""
    import uuid

    store, close = await _make_store(kind)
    try:
        record = {
            "symbol": "TCS", "agent": "technical", "score": 61.0, "confidence": 0.5,
            "stance": "neutral", "source": "algo", "model": "algo",
            "evidence_hash": "abc123", "prompt_version": "", "prompt_checksum": "",
            "schema_version": "2.0",
            "verdict": {"agent": "technical", "symbol": "TCS", "score": 61.0,
                        "key_points": [], "abstain": False, "latency_ms": 0,
                        "rejected_claims": [], "agent_version": "1.0.0"},
            "evidence": {"symbol": "TCS", "facts": [{"id": "f1", "metric": "rsi14"}]},
        }
        run_id = str(uuid.uuid4())
        result = CycleResult(
            run_id=run_id, started_at=_now(), finished_at=_now(), regime=Regime.NEUTRAL,
            universe_size=1, screened=1, ranked=1, picks=[], decision_audit=[record],
        )
        await store.save_run(result)

        rows = await store.get_decisions("TCS")
        assert [r["agent"] for r in rows] == ["technical"]
        assert str(rows[0]["run_id"]) == run_id
        assert rows[0]["evidence_hash"] == "abc123"
        assert rows[0]["evidence"]["facts"][0]["metric"] == "rsi14"
        assert rows[0]["verdict"]["agent"] == "technical"
        assert await store.get_decisions("ZZNEVER") == []
    finally:
        if close:
            await close.close()


@pytest.mark.parametrize("kind", BACKENDS)
async def test_company_tags_and_research_verdicts_round_trip(kind):
    """P-9: tags are a stored lookup and every research verdict is kept for later measurement."""
    store, close = await _make_store(kind)
    try:
        await store.save_company_tag({
            "symbol": "AARTIIND", "tags": ["specialty chemicals"], "quote": "x" * 30,
            "source": "business_summary", "tagged_at": _now().isoformat(),
        })
        await store.save_company_tag({          # a re-tag replaces, it does not duplicate
            "symbol": "AARTIIND", "tags": ["agrochemicals"], "quote": "y" * 30,
            "source": "business_summary", "tagged_at": _now().isoformat(),
        })
        tags = [t for t in await store.get_company_tags() if t["symbol"] == "AARTIIND"]
        assert len(tags) == 1 and list(tags[0]["tags"]) == ["agrochemicals"]

        row = {
            "request_id": "req-1", "symbol": "TCS", "algo_rank": 3, "probability": 0.61,
            "action": "ACCUMULATE", "verdict": "reject", "summary": "s",
            "concerns": [{"claim": "c", "cites": ["d1"]}], "uncited": [], "model": "m",
            "prompt_version": "v", "reading": "chem|mid", "reading_text": "Chemicals",
            "decided_at": _now().isoformat(), "cached": False,
            "payload": {"verdict": "reject", "summary": "s", "sources": [{"id": "d1", "url": "https://x/1"}]},
            "profile_id": "size.mid", "profile_score": 1.234567891,
        }
        await store.save_research_verdicts([row])
        saved = [r for r in await store.get_research_verdicts() if r["request_id"] == "req-1"]
        assert len(saved) == 1 and saved[0]["verdict"] == "reject" and saved[0]["algo_rank"] == 3
        assert saved[0]["concerns"][0]["cites"] == ["d1"]
        assert saved[0]["payload"]["sources"][0]["url"] == "https://x/1", "the whole verdict is kept"
        assert saved[0]["profile_id"] == "size.mid" and saved[0]["profile_score"] == 1.234567891, (
            "the score the list was ordered by is kept, unrounded (Stage 6 joins outcomes to it)")
        assert await store.get_research_verdicts(since=_now() + timedelta(days=1)) == []
    finally:
        if close:
            await close.close()
