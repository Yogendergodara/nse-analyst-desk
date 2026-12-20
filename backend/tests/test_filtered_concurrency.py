"""P-6: filtered reads take no global lock (NEXT_FIXES P-6, definition of done).

What can break and would matter: one user's filtered search blocking every other user with
"a cycle is already running" (409), or filtered requests silently queued behind each other so a
second user waits for the first user's whole research run. Through the running app, with a fake
research agent (no model).
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
import alphadesk.api.filtered_routes as routes
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents.research_verdict import Verdict
from alphadesk.services.filtered_top import VerdictCache

PASSWORD = "Str0ng!Passphrase42"
WAIT_FOR_OTHER_S = 3.0


class RendezvousAgent:
    """Approves every name, but each call first waits (briefly) until a call for the OTHER query
    is in flight too. If the two requests ever overlap, `overlapped` becomes True; if the app ran
    them one after the other, no call ever sees the other query and it stays False."""

    def __init__(self) -> None:
        self.inflight: dict[str, int] = {}
        self.overlapped = False
        self.queries: set[str] = set()

    async def judge(self, candidate, reading_text, questions=()):
        self.queries.add(reading_text)
        self.inflight[reading_text] = self.inflight.get(reading_text, 0) + 1
        try:
            deadline = time.monotonic() + WAIT_FOR_OTHER_S
            while not self.overlapped and time.monotonic() < deadline:
                if any(n > 0 for q, n in self.inflight.items() if q != reading_text):
                    self.overlapped = True
                    break
                await asyncio.sleep(0.01)
        finally:
            self.inflight[reading_text] -= 1
        return Verdict(symbol=candidate.symbol, verdict="approve", summary="fine")


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 502)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


def _user(client, email):
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    token = client.post("/api/auth/login", json={"email": email, "password": PASSWORD}
                        ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_two_users_filtering_during_a_running_cycle_both_get_answers_at_the_same_time(
        client, monkeypatch):
    """The headline failure: 'Two users filtering at the same time both get answers; neither gets
    a cycle is already running'. The published run's lock is held throughout (as the main cycle
    route holds it), both requests must be answered, and they must actually overlap - a lock
    that queued them would still return two 200s, so overlap is asserted, not assumed."""
    agent = RendezvousAgent()
    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)                # keyword reader
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: agent)
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))
    alice, bob = _user(client, "p6-alice@example.com"), _user(client, "p6-bob@example.com")
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()

    def post(headers, query):
        return client.post("/api/picks/filtered", json={"query": query}, headers=headers)

    monkeypatch.setitem(app_module.STATE, "running", True)     # a full cycle is "running"
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(post, alice, "top 10 chemical companies")
        b = pool.submit(post, bob, "top 10 pharma companies")
        ra, rb = a.result(timeout=300), b.result(timeout=300)

    for r in (ra, rb):
        assert r.status_code == 200, (r.status_code, r.text[:300])
        assert "already running" not in r.text
        assert r.json()["rows"], r.json()["message"]
    assert len(agent.queries) == 2, agent.queries
    assert agent.overlapped, "the two filtered requests ran one after the other"
    assert app_module.STATE["running"] is True, "a filtered request must not touch the cycle lock"
