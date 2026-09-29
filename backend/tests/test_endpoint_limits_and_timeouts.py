"""Rate limits and timeouts for the expensive endpoints, and that timeouts are enforced (G2).

`/api/picks/filtered` and `/api/analysis/themed` each start a cycle over a sector (the
filtered one also makes a model call per researched name) and fell under the generic
300-per-minute default. And `timeout_for()` had no caller: the table of timeouts was declared
and nothing enforced any of them - a control that reads as present in review and does nothing.
"""

from __future__ import annotations

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.api import contracts
from alphadesk.api.contracts import RateLimit, limit_for, timeout_for
from alphadesk.api.middleware import TimeoutMiddleware
from alphadesk.config import settings


# ------------------------------------------------------------------- the limits


@pytest.mark.parametrize("path", ["/api/picks/filtered", "/api/analysis/themed"])
def test_the_expensive_query_endpoints_have_their_own_limit(path):
    limit = limit_for("POST", path)
    assert limit is not contracts.ENDPOINT_LIMITS["*"], "still on the generic default"
    assert limit.window_seconds >= 3600 and limit.requests <= 60, (
        "a cycle over a sector cannot be allowed at 300 a minute"
    )


def test_a_filtered_query_is_no_cheaper_than_a_full_analysis():
    """It runs a cycle and then a model call per researched name."""
    filtered = limit_for("POST", "/api/picks/filtered")
    full = limit_for("POST", "/api/analysis/run")
    assert filtered.requests / filtered.window_seconds <= full.requests / full.window_seconds


def test_the_limit_is_enforced_on_the_running_app(monkeypatch):
    app_module.adapter = get_adapter("mock", 30)
    monkeypatch.setitem(contracts.ENDPOINT_LIMITS, "POST /api/picks/filtered", RateLimit(2, 3600))
    with TestClient(app_module.app, raise_server_exceptions=False) as client:
        bus = app_module.STATE.get("bus")
        if bus is not None:
            bus.clear_rate_limits()
        email, password = "limits@example.com", "Str0ng!Passphrase42"
        client.post("/api/auth/register", json={"email": email, "password": password})
        token = client.post("/api/auth/login", json={"email": email, "password": password}
                            ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        # an invalid body is refused by validation, but the limiter sits in front of it
        statuses = [client.post("/api/picks/filtered", json={}, headers=headers).status_code
                    for _ in range(4)]
    assert statuses[:2] == [422, 422] and statuses[2:] == [429, 429]


# ------------------------------------------------------------------ the timeouts


def test_the_filtered_timeout_fits_the_research_budget():
    """The route may legitimately run for the budget plus ranking and one batch; a timeout
    below the budget would cut off the very mechanism designed to answer within it."""
    assert timeout_for("POST", "/api/picks/filtered") > settings.research_time_budget_s


def test_the_filtered_timeout_follows_the_configured_budget(monkeypatch):
    before = timeout_for("POST", "/api/picks/filtered")
    monkeypatch.setattr(settings, "research_time_budget_s", settings.research_time_budget_s + 100)
    assert timeout_for("POST", "/api/picks/filtered") == pytest.approx(before + 100)


def test_the_cycle_endpoints_can_run_as_long_as_a_real_cycle_does():
    """Measured on real data: 24 s without the model, more with it. The old 30 s figure
    was never enforced; enforced, it would have killed real runs."""
    for path in ("/api/analysis/run", "/api/analysis/themed"):
        assert timeout_for("POST", path) >= 90.0


def _slow_app(seconds: float):
    app = FastAPI()

    @app.get("/slow")
    async def slow():
        import asyncio

        await asyncio.sleep(seconds)
        return {"ok": True}

    @app.get("/fast")
    async def fast():
        return {"ok": True}

    app.add_middleware(TimeoutMiddleware)
    return app


def test_a_request_over_its_timeout_is_answered_504_in_the_error_envelope(monkeypatch):
    monkeypatch.setattr(contracts, "ENDPOINT_TIMEOUTS", {"*": 0.15})
    with TestClient(_slow_app(2.0)) as client:
        started = time.perf_counter()
        res = client.get("/slow")
        elapsed = time.perf_counter() - started

    assert res.status_code == 504 and elapsed < 1.5, "the handler was not cut off"
    error = res.json()["error"]
    assert error["code"] == "timeout" and "0.15" in error["message"]


def test_a_request_inside_its_timeout_is_untouched(monkeypatch):
    monkeypatch.setattr(contracts, "ENDPOINT_TIMEOUTS", {"*": 5.0})
    with TestClient(_slow_app(0.0)) as client:
        assert client.get("/fast").json() == {"ok": True}


def test_the_running_app_enforces_timeouts(monkeypatch):
    """Through the real middleware stack: `timeout_for` has a production caller."""
    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app, raise_server_exceptions=False) as client:
        healthy = client.get("/api/universe?limit=5").status_code
        monkeypatch.setattr(contracts, "ENDPOINT_TIMEOUTS", {"*": 0.00001})
        starved = client.get("/api/universe?limit=5")
    assert healthy == 200 and starved.status_code == 504
    assert starved.json()["error"]["code"] == "timeout"


def test_the_status_endpoint_is_never_timed_out(monkeypatch):
    """It is what an operator reads when everything else is slow."""
    app_module.adapter = get_adapter("mock", 30)
    monkeypatch.setattr(contracts, "ENDPOINT_TIMEOUTS", {"*": 0.00001})
    with TestClient(app_module.app, raise_server_exceptions=False) as client:
        assert client.get("/api/system/status").status_code == 200


def test_a_timed_out_handler_is_actually_cancelled_not_left_running(monkeypatch):
    """A 504 that leaves the handler burning a worker only hides the slowness."""
    import asyncio

    state = {"cancelled": False, "finished": False}
    app = FastAPI()

    @app.get("/hang")
    async def hang():
        try:
            await asyncio.sleep(5)
            state["finished"] = True
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    app.add_middleware(TimeoutMiddleware)
    monkeypatch.setattr(contracts, "ENDPOINT_TIMEOUTS", {"*": 0.1})
    with TestClient(app) as client:
        assert client.get("/hang").status_code == 504
    assert state == {"cancelled": True, "finished": False}
