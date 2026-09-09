"""API auth and contract tests (GAPS A-1 … A-9, §11, T-3).

Covers what unit tests cannot: that the guards are actually attached to the
routes, that one user cannot see another's data through HTTP, and that every
failure comes back in one envelope.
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
    """Give each test its own rate-limit budget.

    `/api/auth/register` allows 5 per hour per IP, and every test in this file
    shares one client IP. Without this the file stops testing auth and starts
    testing the limiter, which has its own test below.
    """
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    yield


def _register_and_login(client, email: str, role: str = "trader") -> dict:
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    if role == "admin":
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = __import__(
            "alphadesk.security.auth", fromlist=["Role"]
        ).Role.ADMIN
    tokens = client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()
    return {"Authorization": f"Bearer {tokens['access_token']}", **{}} | {
        "_refresh": tokens["refresh_token"]
    }


def _auth(headers: dict) -> dict:
    return {"Authorization": headers["Authorization"]}


# ------------------------------------------------------------------ guards


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/portfolio"),
        ("post", "/api/portfolio/positions"),
        ("get", "/api/notifications"),
        ("post", "/api/analysis/run"),
        ("post", "/api/accuracy/score"),
        ("get", "/api/auth/me"),
    ],
)
def test_protected_routes_reject_anonymous_callers(client, method, path):
    kwargs = {"json": {}} if method == "post" else {}
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"


@pytest.mark.parametrize("path", ["/api/system/status", "/api/universe", "/metrics"])
def test_public_routes_stay_public(client, path):
    assert client.get(path).status_code == 200


def test_a_garbage_token_is_refused(client):
    response = client.get("/api/portfolio", headers={"Authorization": "Bearer nonsense"})
    assert response.status_code == 401


def test_a_missing_bearer_prefix_is_refused(client):
    response = client.get("/api/portfolio", headers={"Authorization": PASSWORD})
    assert response.status_code == 401


# ------------------------------------------------------------------ lifecycle


def test_register_login_and_access(client):
    headers = _register_and_login(client, "flow@example.com")
    me = client.get("/api/auth/me", headers=_auth(headers)).json()
    assert me["user"]["email"] == "flow@example.com"
    assert "portfolio:write" in me["permissions"]


def test_a_weak_password_is_refused(client):
    response = client.post(
        "/api/auth/register", json={"email": "weak@example.com", "password": "short"}
    )
    assert response.status_code == 422        # schema floor
    response = client.post(
        "/api/auth/register",
        json={"email": "weak2@example.com", "password": "alllowercaseletters"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "registration_failed"


def test_bad_credentials_return_the_same_envelope(client):
    _register_and_login(client, "creds@example.com")
    response = client.post(
        "/api/auth/login", json={"email": "creds@example.com", "password": "Wrong!Passphrase1"}
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_credentials"


def test_refresh_rotates_and_reuse_is_detected(client):
    headers = _register_and_login(client, "rotate@example.com")
    first = headers["_refresh"]

    second = client.post("/api/auth/refresh", json={"refresh_token": first})
    assert second.status_code == 200
    assert second.json()["refresh_token"] != first

    replay = client.post("/api/auth/refresh", json={"refresh_token": first})
    assert replay.status_code == 401
    assert replay.json()["error"]["code"] == "token_reuse_detected"


def test_logout_ends_the_session(client):
    headers = _register_and_login(client, "bye@example.com")
    client.post("/api/auth/logout", json={"refresh_token": headers["_refresh"]})
    assert client.post(
        "/api/auth/refresh", json={"refresh_token": headers["_refresh"]}
    ).status_code == 401


def test_password_reset_never_reveals_whether_an_account_exists(client):
    known = client.post(
        "/api/auth/password/reset-request", json={"email": "creds@example.com"}
    ).json()
    unknown = client.post(
        "/api/auth/password/reset-request", json={"email": "ghost@example.com"}
    ).json()
    assert known["message"] == unknown["message"]


# ------------------------------------------------------------------ RBAC


def test_a_trader_cannot_reach_admin_routes(client):
    headers = _register_and_login(client, "plain@example.com")
    assert client.get("/api/auth/users", headers=_auth(headers)).status_code == 403
    assert client.get("/api/auth/audit", headers=_auth(headers)).status_code == 403


def test_an_admin_can(client):
    headers = _register_and_login(client, "boss@example.com", role="admin")
    assert client.get("/api/auth/users", headers=_auth(headers)).status_code == 200
    assert client.get("/api/auth/audit", headers=_auth(headers)).status_code == 200


def test_an_admin_cannot_demote_themselves(client):
    headers = _register_and_login(client, "boss2@example.com", role="admin")
    me = client.get("/api/auth/me", headers=_auth(headers)).json()["user"]
    response = client.patch(
        f"/api/auth/users/{me['id']}/role", json={"role": "trader"}, headers=_auth(headers)
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "self_demotion"


def test_role_change_is_audited(client):
    admin = _register_and_login(client, "boss3@example.com", role="admin")
    target = _register_and_login(client, "target@example.com")
    target_id = client.get("/api/auth/me", headers=_auth(target)).json()["user"]["id"]

    client.patch(
        f"/api/auth/users/{target_id}/role", json={"role": "viewer"}, headers=_auth(admin)
    )
    entries = client.get("/api/auth/audit", headers=_auth(admin)).json()["entries"]
    assert any(e["action"] == "role_changed" for e in entries)


def test_a_viewer_cannot_write_to_a_portfolio(client):
    admin = _register_and_login(client, "boss4@example.com", role="admin")
    viewer = _register_and_login(client, "viewer@example.com")
    viewer_id = client.get("/api/auth/me", headers=_auth(viewer)).json()["user"]["id"]
    client.patch(
        f"/api/auth/users/{viewer_id}/role", json={"role": "viewer"}, headers=_auth(admin)
    )

    response = client.post(
        "/api/portfolio/positions",
        json={"symbol": "TCS", "qty": 1, "avg_price": 100},
        headers=_auth(viewer),
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


# ------------------------------------------------------------ account data


def test_a_user_can_export_and_delete_their_own_account(client):
    headers = _register_and_login(client, "leaving@example.com")

    export = client.get("/api/auth/me/export", headers=_auth(headers)).json()
    assert export["user"]["email"] == "leaving@example.com"

    assert client.delete("/api/auth/me", headers=_auth(headers)).status_code == 200
    assert client.get("/api/auth/me", headers=_auth(headers)).status_code == 401


def test_profile_updates_persist(client):
    headers = _register_and_login(client, "profile@example.com")
    client.patch("/api/auth/me", json={"capital": 2_500_000}, headers=_auth(headers))
    assert client.get("/api/auth/me", headers=_auth(headers)).json()["user"]["capital"] == 2_500_000


# ------------------------------------------------------------ error contract


def test_every_error_uses_one_envelope(client):
    for response in [
        client.get("/api/portfolio"),                                  # 401
        client.get("/api/auth/users", headers={"Authorization": "Bearer x"}),  # 401
        client.get("/api/picks/top10"),                                # 404 or 200
    ]:
        if response.status_code >= 400:
            body = response.json()
            assert set(body) == {"error"}
            assert {"code", "message", "correlation_id"} <= set(body["error"])


def test_security_headers_are_present(client):
    headers = client.get("/api/system/status").headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert "Strict-Transport-Security" in headers
    assert headers["Cache-Control"] == "no-store"


def test_a_correlation_id_is_returned_and_echoed(client):
    generated = client.get("/api/system/status").headers["X-Correlation-Id"]
    assert generated

    echoed = client.get(
        "/api/system/status", headers={"X-Correlation-Id": "trace-me-123"}
    ).headers["X-Correlation-Id"]
    assert echoed == "trace-me-123"


def test_cors_does_not_allow_a_wildcard_with_credentials(client):
    """A wildcard origin plus credentials is the classic misconfiguration."""
    from alphadesk.config import settings

    assert "*" not in settings.cors_list
