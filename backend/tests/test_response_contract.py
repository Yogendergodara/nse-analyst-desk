"""The filtered answer explains itself (QUERY_ROUTING §10, H16).

What can break and would matter: a trace whose numbers do not add up (a filter that "removed 12" out
of a list that shrank by 30); the profile shown differing from the one that ordered the rows; a
refused query pretending to have steps; alternatives invented by the keyword reader.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
import alphadesk.api.filtered_routes as routes
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents.research_verdict import Verdict
from alphadesk.security.auth import Role
from alphadesk.services.filtered_top import VerdictCache


class Agent:
    async def judge(self, candidate, reading_text, questions=()):
        return Verdict(symbol=candidate.symbol, verdict="approve", summary="ok")


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 502)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        email = "contract@example.com"
        c.post("/api/auth/register", json={"email": email, "password": "Str0ng!Passphrase42"})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        c.headers["Authorization"] = "Bearer " + c.post(
            "/api/auth/login", json={"email": email, "password": "Str0ng!Passphrase42"}).json()["access_token"]
        yield c


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, client):
    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: Agent())
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()


def _ask(client, query):
    return client.post("/api/picks/filtered", json={"query": query}).json()


def test_the_answer_carries_every_field_of_the_contract(client):
    out = _ask(client, "top 10 mid cap chemical companies")
    for key in ("read_as", "alternatives", "concepts_applied", "concepts_ignored",
                "concepts_unavailable", "profile", "trace", "rows", "closest", "meta"):
        assert key in out, key
    assert out["concepts_applied"] == ["filter.sector", "filter.size"]
    assert out["alternatives"] == [], "the keyword reader proposes no alternatives"
    assert all({"text", "why"} <= set(i) for i in out["concepts_ignored"])


def test_the_trace_adds_up_from_the_universe_to_the_eligible_list(client):
    """Each step starts where the previous one ended, and the last filter ends at the eligible count."""
    out = _ask(client, "top 10 mid cap chemical companies")
    steps = out["trace"]["steps"]
    assert steps[0]["in"] == len(app_module.adapter.universe())
    filters = [s for s in steps if s["step"].startswith("filter.")]
    assert [s["step"] for s in filters] == ["filter.sector", "filter.size"]
    for a, b in zip(steps, steps[1:]):
        assert b["in"] == a["out"], (a, b)
    assert filters[-1]["out"] == out["meta"]["eligible"]
    assert all(s["in"] - s["out"] == s.get("removed_count", s["in"] - s["out"]) for s in steps)


def test_the_profile_shown_is_the_profile_that_ordered_the_rows(client):
    out = _ask(client, "top 10 mid tier companies")
    assert out["profile"]["id"] == out["pipeline"]["profile"]["id"] == "size.mid"
    assert abs(sum(out["profile"]["weights"].values()) - 1.0) < 1e-9
    scored = [s for s in out["trace"]["steps"] if s["step"] == "score.profile"]
    assert scored and scored[0]["profile"] == "size.mid"
    assert out["trace"]["plan_hash"].startswith("sha256:") and out["trace"]["pipeline_hash"]


def test_a_beginner_trace_shows_how_many_the_eligibility_rules_removed(client):
    out = _ask(client, "safe stocks for beginners")
    step = next(s for s in out["trace"]["steps"] if s["step"] == "eligibility.preset.beginner")
    # Beginner exclusions are reported in the separate safety section, not among the unrankable.
    excluded = [u for u in out["left_out_for_safety"]["names"]
                if u["reason"].startswith("not beginner-safe")]
    assert step["in"] - step["out"] == len(excluded) > 0
    assert not any(u["reason"].startswith("not beginner-safe") for u in out["unrankable"])


def test_a_refused_query_has_a_trace_with_no_steps(client):
    out = _ask(client, "intraday stocks for today")
    assert out["status"] == "refused" and out["trace"]["steps"] == []
    assert out["profile"] is None and out["concepts_applied"] == []
