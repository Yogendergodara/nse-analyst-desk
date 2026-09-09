"""The kill switch, reachable (GAPS R-4).

A halt control that only exists as a module-level object is not a control: on
the day you need it there is no way to press it. These tests cover the path an
operator actually takes.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.security.auth import Role

PASSWORD = "Str0ng!Passphrase42"


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(autouse=True)
def _clean(client):
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    app_module.cycle_mod.KILL_SWITCH.engaged = False
    app_module.cycle_mod.KILL_SWITCH.reason = None
    yield
    app_module.cycle_mod.KILL_SWITCH.engaged = False
    app_module.cycle_mod.KILL_SWITCH.reason = None


def _headers(client, email: str, admin: bool = False) -> dict:
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    if admin:
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
    token = client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_an_admin_can_halt_the_desk(client):
    headers = _headers(client, "ks-admin@example.com", admin=True)

    response = client.post(
        "/api/system/kill-switch", json={"reason": "vendor feed is lying"},
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["engaged"] is True
    assert app_module.cycle_mod.KILL_SWITCH.engaged is True


def test_the_reason_records_who_pressed_it(client):
    """Afterwards, someone will ask who stopped the desk and why."""
    headers = _headers(client, "ks-who@example.com", admin=True)
    client.post(
        "/api/system/kill-switch", json={"reason": "suspected bad prints"},
        headers=headers,
    )

    state = client.get("/api/system/kill-switch", headers=headers).json()
    assert "suspected bad prints" in state["reason"]
    assert "ks-who@example.com" in state["reason"]
    assert state["history"][-1]["event"] == "engaged"


def test_an_ordinary_trader_cannot_halt_the_desk(client):
    headers = _headers(client, "ks-trader@example.com")

    response = client.post(
        "/api/system/kill-switch", json={"reason": "i felt like it"}, headers=headers
    )

    assert response.status_code in (401, 403)
    assert app_module.cycle_mod.KILL_SWITCH.engaged is False


def test_an_anonymous_caller_cannot_halt_the_desk(client):
    response = client.post("/api/system/kill-switch", json={"reason": "no auth"})
    assert response.status_code in (401, 403)
    assert app_module.cycle_mod.KILL_SWITCH.engaged is False


def test_an_anonymous_caller_cannot_clear_it_either(client):
    app_module.cycle_mod.KILL_SWITCH.engage("real halt")
    assert client.delete("/api/system/kill-switch").status_code in (401, 403)
    assert app_module.cycle_mod.KILL_SWITCH.engaged is True


def test_an_admin_can_clear_it(client):
    headers = _headers(client, "ks-clear@example.com", admin=True)
    app_module.cycle_mod.KILL_SWITCH.engage("halted for a test")

    response = client.delete("/api/system/kill-switch", headers=headers)

    assert response.status_code == 200
    assert response.json()["engaged"] is False


def test_engaging_twice_is_reported_honestly(client):
    """The second press must not overwrite the original reason: the first one is
    what actually explains the halt."""
    headers = _headers(client, "ks-twice@example.com", admin=True)

    first = client.post(
        "/api/system/kill-switch", json={"reason": "original cause"}, headers=headers
    ).json()
    second = client.post(
        "/api/system/kill-switch", json={"reason": "someone else pressing it"},
        headers=headers,
    ).json()

    assert first["changed"] is True
    assert second["changed"] is False
    assert "original cause" in second["reason"]


def test_clearing_a_switch_that_is_already_off_changes_nothing(client):
    headers = _headers(client, "ks-noop@example.com", admin=True)
    response = client.delete("/api/system/kill-switch", headers=headers).json()
    assert response["changed"] is False
    assert response["engaged"] is False


def test_the_status_page_shows_the_halt(client):
    """An operator checking whether the desk is running must not have to know
    about a separate endpoint."""
    headers = _headers(client, "ks-status@example.com", admin=True)
    client.post(
        "/api/system/kill-switch", json={"reason": "visible on status"}, headers=headers
    )

    status = client.get("/api/system/status").json()
    assert status["kill_switch"]["engaged"] is True
