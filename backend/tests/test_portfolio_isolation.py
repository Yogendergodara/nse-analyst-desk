"""One user, one book (GAPS A-3, §6).

`positions.user_id` existed in the schema from migration 001 with a foreign key
added in 002. The application layer never used it: every user saw, and could
delete, every other user's holdings. The route carried a docstring promising
"a user sees only their own book" the whole time — a comment asserting a
guarantee the code did not provide, which is worse than no comment at all.

Permission tests did not catch it. They check *whether* a caller may write to a
portfolio, never *whose* portfolio they get.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.data.store import MemoryStore
from alphadesk.services.portfolio import PortfolioService

PASSWORD = "Str0ng!Passphrase42"


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(autouse=True)
def _fresh_limiter(client):
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    yield


def _auth(client, email: str) -> dict:
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    token = client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _positions(client, headers) -> list[dict]:
    return client.get("/api/portfolio", headers=headers).json().get("positions", [])


# ------------------------------------------------------------------ over HTTP


def test_one_user_does_not_see_anothers_holdings(client):
    alice = _auth(client, "iso-alice@example.com")
    bob = _auth(client, "iso-bob@example.com")

    client.post(
        "/api/portfolio/positions",
        json={"symbol": "WIPRO", "qty": 7, "avg_price": 400.0}, headers=alice,
    )

    assert [p["symbol"] for p in _positions(client, alice)] == ["WIPRO"]
    assert _positions(client, bob) == [], "bob is reading alice's book"


def test_a_new_account_starts_empty(client):
    """The desk's own paper book must not appear as a new user's holdings."""
    fresh = _auth(client, "iso-fresh@example.com")
    assert _positions(client, fresh) == []


def test_one_user_cannot_delete_anothers_position(client):
    alice = _auth(client, "iso-owner@example.com")
    mallory = _auth(client, "iso-mallory@example.com")

    created = client.post(
        "/api/portfolio/positions",
        json={"symbol": "INFY", "qty": 3, "avg_price": 1500.0}, headers=alice,
    ).json()

    attempt = client.delete(f"/api/portfolio/positions/{created['id']}", headers=mallory)

    assert attempt.status_code == 404
    assert len(_positions(client, alice)) == 1, "the position was deleted anyway"


def test_someone_elses_id_reads_as_missing_not_forbidden(client):
    """403 would confirm the position exists, and let a caller enumerate other
    users' holdings one id at a time."""
    alice = _auth(client, "iso-enum-a@example.com")
    mallory = _auth(client, "iso-enum-m@example.com")

    created = client.post(
        "/api/portfolio/positions",
        json={"symbol": "ITC", "qty": 2, "avg_price": 450.0}, headers=alice,
    ).json()

    real = client.delete(f"/api/portfolio/positions/{created['id']}", headers=mallory)
    invented = client.delete("/api/portfolio/positions/does-not-exist", headers=mallory)

    assert real.status_code == invented.status_code == 404


def test_a_position_is_stamped_with_its_owner(client):
    alice = _auth(client, "iso-stamp@example.com")
    created = client.post(
        "/api/portfolio/positions",
        json={"symbol": "SBIN", "qty": 5, "avg_price": 600.0}, headers=alice,
    ).json()
    assert created["user_id"]


def test_a_corporate_action_filed_by_one_user_leaves_others_alone(client):
    """Otherwise one user filing a split silently rewrites every other user's
    quantity and average price in that symbol."""
    alice = _auth(client, "iso-ca-a@example.com")
    bob = _auth(client, "iso-ca-b@example.com")
    holding = {"symbol": "HDFCBANK", "qty": 10, "avg_price": 1600.0}

    client.post("/api/portfolio/positions", json=holding, headers=alice)
    client.post("/api/portfolio/positions", json=holding, headers=bob)

    client.post(
        "/api/portfolio/corporate-action",
        json={"symbol": "HDFCBANK", "action_type": "split",
              "ratio_num": 2, "ratio_den": 1},
        headers=alice,
    )

    alice_qty = next(p["qty"] for p in _positions(client, alice) if p["symbol"] == "HDFCBANK")
    bob_qty = next(p["qty"] for p in _positions(client, bob) if p["symbol"] == "HDFCBANK")

    assert alice_qty != 10, "the split was not applied to the filer"
    assert bob_qty == 10, "the split rewrote another user's holding"


# --------------------------------------------------------------- at the store


def _service() -> PortfolioService:
    return PortfolioService(MemoryStore())


def test_the_store_filters_by_owner():
    svc = _service()

    async def run():
        await svc.add("TCS", 1, 100.0, user_id="u1")
        await svc.add("INFY", 1, 100.0, user_id="u2")
        return await svc.all(user_id="u1"), await svc.all(user_id="u2"), await svc.all()

    one, two, everyone = asyncio.run(run())

    assert [p.symbol for p in one] == ["TCS"]
    assert [p.symbol for p in two] == ["INFY"]
    assert len(everyone) == 2, "an unscoped read is still the whole desk"


def test_an_unscoped_read_is_deliberate_not_accidental():
    """Desk-wide jobs — the nightly scorer, corporate actions — legitimately
    need the whole book. That path stays, but a request must never take it."""
    svc = _service()

    async def run():
        await svc.add("TCS", 1, 100.0, user_id="u1")
        return await svc.all()

    assert len(asyncio.run(run())) == 1


def test_fetching_by_id_respects_the_owner():
    svc = _service()

    async def run():
        created = await svc.add("TCS", 1, 100.0, user_id="u1")
        return (
            await svc.get(created.id, user_id="u1"),
            await svc.get(created.id, user_id="u2"),
        )

    mine, theirs = asyncio.run(run())

    assert mine is not None
    assert theirs is None


def test_the_desks_own_paper_book_is_unowned():
    """Tracked picks (FR-508) belong to the desk, not to whoever happened to
    trigger the cycle — they must not appear in that user's holdings."""
    from alphadesk.domain.types import Action, Recommendation

    svc = _service()
    pick = Recommendation(
        symbol="TCS", name="TCS", sector="IT", rank=1, action=Action.BUY,
        conviction=80.0, dispersion=0.1, ml_probability=0.6,
        entry_low=99.0, entry_high=101.0, stop_loss=95.0, target1=110.0,
        target2=120.0, risk_reward=2.0, suggested_qty=10, horizon="swing",
        thesis="t", invalidation="i",
    )

    async def run():
        await svc.track_picks([pick])
        return await svc.all(user_id="u1"), await svc.all()

    for_user, desk_wide = asyncio.run(run())

    assert for_user == [], "the desk's paper book leaked into a user's portfolio"
    assert len(desk_wide) == 1
