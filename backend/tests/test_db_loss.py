"""The database dies mid-request (GAPS T-6).

`test_load_chaos.py` proves the notification dispatcher survives a dead store. It did
not cover the two places the app itself writes to the store *after* the expensive
work is done - end of a cycle, and every alert. A 500 there throws away a finished
analysis and, worse, stops a CRITICAL alert from being delivered because it could
not first be recorded.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.domain.types import Notification
from alphadesk.security.auth import Role

PASSWORD = "Str0ng!Passphrase42"


async def _down(*args, **kwargs):
    raise ConnectionError("database is down")


@pytest.fixture
def client():
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def admin(client):
    email = "dbloss@example.com"
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    service = app_module.STATE["auth"]
    service.users[service._by_email[email]].role = Role.ADMIN
    token = client.post("/api/auth/login", json={"email": email, "password": PASSWORD}
                        ).json()["access_token"]
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    return {"Authorization": f"Bearer {token}"}


def test_a_finished_analysis_is_served_even_if_it_cannot_be_saved(client, admin, monkeypatch):
    monkeypatch.setattr(app_module.STATE["store"], "save_run", _down)
    monkeypatch.setattr(app_module.STATE["store"], "save_position", _down, raising=False)

    res = client.post("/api/analysis/run", json={}, headers=admin)

    assert res.status_code == 200, "the analysis was computed; losing the DB must not discard it"
    body = res.json()
    assert body["picks"] or body["degraded"]
    assert body["agent_stats"]["persistence"]["saved"] is False
    assert "database is down" in body["agent_stats"]["persistence"]["error"]
    assert app_module.STATE["last_cycle"] is not None
    assert app_module.STATE["running"] is False, "a failed save must not wedge the run lock"


def test_a_healthy_store_reports_the_run_as_saved(client, admin):
    """The null."""
    body = client.post("/api/analysis/run", json={}, headers=admin).json()
    assert body["agent_stats"]["persistence"]["saved"] is True


def test_an_alert_is_delivered_even_if_it_cannot_be_recorded(client, monkeypatch):
    """Recording is bookkeeping; delivery is the point. A stop-loss alert must not
    be swallowed because the database that would log it is the thing that is down."""
    monkeypatch.setattr(app_module.STATE["store"], "save_notification", _down)
    delivered = []
    dispatcher = app_module.STATE["dispatcher"]

    async def spy(note):
        delivered.append(note.id)
        return {"in_app": "delivered"}

    monkeypatch.setattr(dispatcher, "dispatch", spy)
    note = Notification(id="00000000-0000-0000-0000-000000000009", user_id=None, symbol="TCS",
                        trigger_type="stop_hit", severity="CRITICAL", title="t", body="b",
                        created_at=datetime.now(timezone.utc))

    asyncio.run(app_module._dispatch([note]))

    assert delivered == [note.id]
