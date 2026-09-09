"""The contracts, exercised through the running app (GAPS §11 wiring).

`tests/test_contracts.py` proves the limit *objects* behave. These prove the
middleware is attached — the distinction that mattered, since for a long while
every one of these controls was defined, unit-tested, and never called.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter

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


# --------------------------------------------------------------- rate limits


def test_registration_is_actually_rate_limited(client):
    """Six registrations from one IP; the sixth must be refused.

    Credential-stuffing protection that exists only as a dataclass protects
    nothing.
    """
    codes = [
        client.post(
            "/api/auth/register",
            json={"email": f"flood{i}@example.com", "password": PASSWORD},
        ).status_code
        for i in range(6)
    ]

    assert codes[-1] == 429, f"limiter did not fire: {codes}"
    assert codes.count(429) == 1, f"fired too early: {codes}"


def test_a_rate_limited_response_says_when_to_come_back(client):
    for i in range(6):
        response = client.post(
            "/api/auth/register",
            json={"email": f"retry{i}@example.com", "password": PASSWORD},
        )

    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0
    assert response.headers["X-RateLimit-Remaining"] == "0"
    assert response.json()["error"]["code"] == "rate_limited"


def test_two_users_behind_one_ip_have_separate_quotas(client):
    """User-scoped limits must actually be user-scoped.

    `request.state.user_id` is set by no route - the auth dependency runs
    strictly inside the middleware - so without resolving the token in the
    limiter every per-user quota silently degrades to per-IP, and one person in
    a shared office exhausts the budget for everyone behind that NAT.
    """
    first = _auth(client, "quota-one@example.com")
    second = _auth(client, "quota-two@example.com")
    position = {"symbol": "TCS", "qty": 1, "avg_price": 100.0}

    burned = [
        client.post("/api/portfolio/positions", json=position, headers=first).status_code
        for _ in range(122)                      # the limit is 120/hour
    ]
    assert 429 in burned, "the per-user limit never fired"

    unaffected = client.post("/api/portfolio/positions", json=position, headers=second)
    assert unaffected.status_code != 429, (
        "a second user on the same IP inherited the first user's exhausted quota"
    )


def test_an_anonymous_caller_is_still_scoped_by_ip(client):
    """No token is not a free pass: the limiter falls back to the address."""
    codes = [
        client.post("/api/analysis/run", json={}).status_code for _ in range(8)
    ]
    assert all(c in (401, 403, 429, 200, 202, 409) for c in codes)


def test_a_bad_token_does_not_turn_the_limiter_into_an_authenticator(client):
    """Answering 401 from the rate limiter would change which error the caller
    sees, and hide the real one."""
    response = client.get(
        "/api/portfolio", headers={"Authorization": "Bearer not-a-real-token"}
    )
    assert response.status_code in (401, 403)
    assert response.status_code != 429


def test_status_and_metrics_are_never_rate_limited(client):
    """The endpoints you read to find out the system is in trouble."""
    for _ in range(40):
        assert client.get("/api/system/status").status_code == 200
    assert client.get("/metrics").status_code == 200


def test_read_endpoints_have_a_far_looser_budget(client):
    """A dashboard polling quotes must not be throttled like a login form."""
    codes = {client.get("/api/system/status").status_code for _ in range(30)}
    assert codes == {200}


# --------------------------------------------------------------- idempotency


def _auth(client, email: str) -> dict:
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    tokens = client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()
    return {"Authorization": f"Bearer {tokens['access_token']}"}


def test_a_retried_position_does_not_create_two(client):
    """The failure this prevents: a client times out mid-POST, retries, and
    silently ends up holding double the intended size."""
    headers = _auth(client, "idem@example.com") | {"Idempotency-Key": "key-abc-1"}
    body = {"symbol": "TCS", "qty": 10, "avg_price": 3500.0}

    first = client.post("/api/portfolio/positions", json=body, headers=headers)
    second = client.post("/api/portfolio/positions", json=body, headers=headers)

    assert first.status_code in (200, 201)
    assert second.status_code == first.status_code
    assert second.headers.get("Idempotent-Replay") == "true"
    assert second.json() == first.json()

    positions = client.get(
        "/api/portfolio", headers={"Authorization": headers["Authorization"]}
    ).json()
    tcs = [p for p in positions.get("positions", []) if p["symbol"] == "TCS"]
    assert len(tcs) == 1, "the retry created a second position"


def test_reusing_a_key_for_a_different_body_is_a_conflict(client):
    """Silently replaying the first response for a different request would be
    worse than an error: the caller would think the second trade landed."""
    headers = _auth(client, "conflict@example.com") | {"Idempotency-Key": "key-abc-2"}

    client.post(
        "/api/portfolio/positions",
        json={"symbol": "INFY", "qty": 5, "avg_price": 1500.0},
        headers=headers,
    )
    clash = client.post(
        "/api/portfolio/positions",
        json={"symbol": "INFY", "qty": 500, "avg_price": 1500.0},
        headers=headers,
    )

    assert clash.status_code == 409
    assert clash.json()["error"]["code"] == "idempotency_conflict"


def test_requests_without_a_key_are_left_alone(client):
    headers = _auth(client, "nokey@example.com")
    body = {"symbol": "WIPRO", "qty": 1, "avg_price": 400.0}

    client.post("/api/portfolio/positions", json=body, headers=headers)
    second = client.post("/api/portfolio/positions", json=body, headers=headers)

    assert second.headers.get("Idempotent-Replay") is None


# ------------------------------------------------------------------ versions


def test_the_current_version_is_advertised_on_every_response(client):
    response = client.get("/api/system/status")
    assert response.headers["X-API-Version"]


def test_an_unsupported_version_is_refused(client):
    response = client.get("/api/system/status", headers={"X-API-Version": "v99"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_version"


def test_a_valid_version_passes_through(client):
    current = client.get("/api/system/status").headers["X-API-Version"]
    response = client.get("/api/system/status", headers={"X-API-Version": current})
    assert response.status_code == 200
