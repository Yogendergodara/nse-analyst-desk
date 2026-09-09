"""A typo must not be able to poison the whole book.

Two defects, one symptom. `POST /api/portfolio/positions` accepted any string
as a ticker and returned 200. The row went in, and from then on every
`GET /api/portfolio` returned 500 - the price generator raises `KeyError` for a
symbol it has never heard of, and the health loop had no guard, so one bad
holding hid every good one. There was no way to see the offending row in the
UI and therefore no way to delete it: the account was simply stuck.

The fix is at both ends deliberately. Validation stops new bad rows; the guard
rescues books that already contain one, and covers the cases validation cannot
- a scrip delisted or renamed after it was added.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import Position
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


def _add(client, headers, **body):
    return client.post("/api/portfolio/positions", json=body, headers=headers)


# =========================================================================
# validation: the bad row never gets in
# =========================================================================


def test_an_unknown_symbol_is_refused(client):
    headers = _auth(client, "val-unknown@example.com")

    response = _add(client, headers, symbol="TOTALLYFAKE", qty=1, avg_price=100.0)

    assert response.status_code == 404


def test_the_refusal_says_what_to_do_about_it(client):
    """A bare 404 on a form the user just filled in is not actionable."""
    headers = _auth(client, "val-message@example.com")

    body = _add(client, headers, symbol="NOTREAL", qty=1, avg_price=100.0).text.lower()

    assert "notreal" in body
    assert "universe" in body or "search" in body


def test_a_real_symbol_is_accepted(client):
    headers = _auth(client, "val-real@example.com")

    response = _add(client, headers, symbol="RELIANCE", qty=10, avg_price=2400.0)

    assert response.status_code == 200
    assert response.json()["symbol"] == "RELIANCE"


def test_lowercase_is_accepted_and_normalised(client):
    """People type what they see. Rejecting `reliance` would be validation
    theatre, not safety."""
    headers = _auth(client, "val-lower@example.com")

    response = _add(client, headers, symbol="  reliance ", qty=5, avg_price=2400.0)

    assert response.status_code == 200
    assert response.json()["symbol"] == "RELIANCE"


@pytest.mark.parametrize(
    "qty, price",
    [(0, 100.0), (-5, 100.0), (10, 0.0), (10, -100.0)],
)
def test_nonsense_quantities_and_prices_are_refused(client, qty, price):
    """A zero-price holding produces an infinite return and poisons every
    aggregate on the page."""
    headers = _auth(client, "val-numbers@example.com")

    response = _add(client, headers, symbol="TCS", qty=qty, avg_price=price)

    assert response.status_code in (400, 422)


def test_a_refused_position_is_not_stored(client):
    """The point is the row, not the status code."""
    headers = _auth(client, "val-notstored@example.com")
    _add(client, headers, symbol="RELIANCE", qty=10, avg_price=2400.0)

    _add(client, headers, symbol="MADEUPCO", qty=1, avg_price=1.0)

    symbols = [
        p["symbol"]
        for p in client.get("/api/portfolio", headers=headers).json()["positions"]
    ]
    assert symbols == ["RELIANCE"]


def test_the_portfolio_still_loads_after_a_rejected_add(client):
    """The original failure mode: the page 500s from then on."""
    headers = _auth(client, "val-stillloads@example.com")
    _add(client, headers, symbol="INFY", qty=10, avg_price=1500.0)
    _add(client, headers, symbol="GARBAGE", qty=1, avg_price=1.0)

    assert client.get("/api/portfolio", headers=headers).status_code == 200


# =========================================================================
# the guard: a book that already contains one still works
# =========================================================================


def _service_with(*positions: Position) -> tuple[PortfolioService, list[Position]]:
    return PortfolioService(MemoryStore()), list(positions)


def _position(symbol: str) -> Position:
    return Position(
        id=f"pos-{symbol}",
        symbol=symbol,
        qty=10,
        avg_price=100.0,
        opened_at=datetime.now(timezone.utc),
        user_id="u-1",
    )


def test_one_unpriceable_holding_does_not_hide_the_others():
    """The whole reason the guard exists. Before it, a single `KeyError` from
    the price generator took the entire response with it."""
    adapter = get_adapter("mock", 30)
    service, positions = _service_with(
        _position("RELIANCE"), _position("DOESNOTEXIST"), _position("TCS")
    )

    health = asyncio.run(service.health(adapter, positions=positions))

    assert {h.symbol for h in health} == {"RELIANCE", "TCS"}


def test_the_skipped_symbol_is_logged(caplog):
    """Silently dropping a holding the user can see in their own list is its
    own bug. The row stays visible; only its score is missing."""
    adapter = get_adapter("mock", 30)
    service, positions = _service_with(_position("DOESNOTEXIST"))

    with caplog.at_level("WARNING"):
        asyncio.run(service.health(adapter, positions=positions))

    assert any("DOESNOTEXIST" in r.getMessage() for r in caplog.records)


def test_an_all_bad_book_returns_empty_rather_than_raising():
    adapter = get_adapter("mock", 30)
    service, positions = _service_with(_position("NOPE1"), _position("NOPE2"))

    assert asyncio.run(service.health(adapter, positions=positions)) == []


def test_a_holding_that_cannot_be_priced_is_still_reported(client):
    """The header said "3 positions" above a table of two. The scorer skipped
    the one it could not price and the route dropped it from the response, so
    the row was invisible - and an invisible row cannot be deleted.

    Validation stops new ones. This covers the books that already have one, and
    the case validation cannot reach: a scrip delisted after it was added.
    """
    headers = _auth(client, "val-unpriced@example.com")
    _add(client, headers, symbol="RELIANCE", qty=10, avg_price=2400.0)

    # Bypass the route the way history does: the position predates validation.
    service = app_module.STATE["portfolio"]
    user_id = client.get("/api/auth/me", headers=headers).json()["user"]["id"]
    asyncio.run(service.add("DELISTEDCO", 5, 100.0, user_id=user_id))

    body = client.get("/api/portfolio", headers=headers).json()

    assert body["counts"]["total"] == 2
    assert [u["symbol"] for u in body["unpriced"]] == ["DELISTEDCO"]
    assert body["counts"]["priced"] == len(body["positions"]) == 1


def test_the_unpriced_row_carries_the_id_needed_to_delete_it(client):
    """Reporting it without its id would show the user a row they still cannot
    remove, which is the same dead end with better cosmetics."""
    headers = _auth(client, "val-deletable@example.com")
    user_id = client.get("/api/auth/me", headers=headers).json()["user"]["id"]
    asyncio.run(app_module.STATE["portfolio"].add("GONECO", 5, 100.0, user_id=user_id))

    unpriced = client.get("/api/portfolio", headers=headers).json()["unpriced"]
    removed = client.delete(
        f"/api/portfolio/positions/{unpriced[0]['position_id']}", headers=headers
    )

    assert removed.status_code in (200, 204)
    assert client.get("/api/portfolio", headers=headers).json()["unpriced"] == []


# =========================================================================
# closing a position
# =========================================================================


def test_a_position_can_be_removed(client):
    """`DELETE /api/portfolio/positions/{id}` worked from the day it was
    written and no button in the product ever called it, so a holding could be
    added and never closed. Implemented is not wired.
    """
    headers = _auth(client, "val-remove@example.com")
    added = _add(client, headers, symbol="RELIANCE", qty=10, avg_price=2400.0).json()

    removed = client.delete(
        f"/api/portfolio/positions/{added['id']}", headers=headers
    )

    assert removed.status_code in (200, 204)
    assert client.get("/api/portfolio", headers=headers).json()["positions"] == []


def test_one_user_cannot_close_anothers_position(client):
    """The delete path is the one place where a wrong id destroys data."""
    alice = _auth(client, "val-rm-alice@example.com")
    bob = _auth(client, "val-rm-bob@example.com")
    hers = _add(client, alice, symbol="TCS", qty=5, avg_price=3500.0).json()

    attempt = client.delete(f"/api/portfolio/positions/{hers['id']}", headers=bob)

    assert attempt.status_code == 404, "an id you do not own must not be enumerable"
    assert len(client.get("/api/portfolio", headers=alice).json()["positions"]) == 1
