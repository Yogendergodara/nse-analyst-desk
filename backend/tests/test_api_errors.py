"""Status codes, error envelope and limits, as a client sees them (GAPS T-3).

`test_api_contracts.py` covers the contract helpers. These call the running app and
check what a caller actually receives when it asks for something that is not there,
sends something malformed, or asks for a page that makes no sense. Written by probing
the live app, which found: an unknown symbol on three endpoints was an unhandled 500;
validation errors and unknown routes bypassed the project's error envelope (so the
frontend, which reads `error.message`, would have shown an array); and `limit` was
unbounded, negative included.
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
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="module")
def headers(client):
    client.post("/api/auth/register", json={"email": "errors@example.com", "password": PASSWORD})
    token = client.post(
        "/api/auth/login", json={"email": "errors@example.com", "password": PASSWORD}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _fresh_limiter(client):
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()


def _envelope(res):
    body = res.json()
    assert set(body) == {"error"}, f"not the project envelope: {body}"
    error = body["error"]
    assert error["code"] and error["message"] and error["correlation_id"]
    assert res.headers["x-correlation-id"] == error["correlation_id"]
    return error


@pytest.mark.parametrize("path", ["detail", "candles", "intraday"])
def test_an_unknown_symbol_is_a_404_not_a_server_error(client, headers, path):
    res = client.get(f"/api/stocks/ZZNOPE/{path}", headers=headers)
    assert res.status_code == 404
    assert _envelope(res)["code"] == "not_found"


def test_a_known_symbol_still_works(client, headers):
    """The null: the guard must not turn real symbols into 404s."""
    symbol = app_module.adapter.universe()[0]["symbol"]
    assert client.get(f"/api/stocks/{symbol}/detail", headers=headers).status_code == 200


def test_a_malformed_body_uses_the_error_envelope_and_names_the_field(client, headers):
    res = client.post("/api/portfolio/positions", headers=headers, json={"symbol": "TCS"})

    assert res.status_code == 422
    error = _envelope(res)
    assert error["code"] == "validation_error"
    fields = [".".join(str(p) for p in item["loc"]) for item in error["detail"]["fields"]]
    assert "body.qty" in fields and "body.avg_price" in fields


def test_a_malformed_query_uses_the_error_envelope(client, headers):
    res = client.get("/api/notifications?limit=abc", headers=headers)
    assert res.status_code == 422 and _envelope(res)["code"] == "validation_error"


def test_an_unknown_route_uses_the_error_envelope(client, headers):
    res = client.get("/api/does-not-exist", headers=headers)
    assert res.status_code == 404 and _envelope(res)["code"] == "not_found"


def test_missing_credentials_and_missing_role_are_distinct_codes(client, headers):
    assert _envelope(client.get("/api/portfolio"))["code"] == "unauthenticated"
    res = client.post("/api/system/kill-switch", headers=headers, json={"reason": "x"})
    assert res.status_code == 403 and _envelope(res)["code"] == "forbidden"


@pytest.mark.parametrize("path", ["/api/notifications", "/api/universe", "/api/search"])
@pytest.mark.parametrize("limit", [0, -3, 100000])
def test_a_page_size_that_makes_no_sense_is_refused(client, headers, path, limit):
    """`LIMIT -3` is a database error; `limit=100000` is a request for the table."""
    res = client.get(f"{path}?limit={limit}", headers=headers)
    assert res.status_code == 422, f"{path}?limit={limit} -> {res.status_code}"


@pytest.mark.parametrize("path", ["/api/notifications", "/api/universe", "/api/search"])
def test_the_largest_allowed_page_is_accepted(client, headers, path):
    assert client.get(f"{path}?limit=100", headers=headers).status_code == 200
