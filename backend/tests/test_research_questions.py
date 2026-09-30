"""Research asks what the query is about, and a cited mismatch removes a name (H15).

HERMETIC: the model is scripted. That the questions reach the prompt and the rules on the reply are
enforced is proven here; whether a real model answers them well is NOT (no working key).

What can break and would matter: a beginner query researched with the same generic prompt as any
other; a bank researched without being asked about NPAs (the metrics no feed carries); a model that
says 'this is not what was asked for' without evidence removing a name; or saying it WITH evidence
and the name staying in as an approval.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from alphadesk.agents.research import Document
from alphadesk.agents.research_verdict import ResearchVerdictAgent, enforce_verdict
from alphadesk.services.filtered_top import Candidate

DOCS = [Document(id="d1", title="Annual report", source="nseindia.com", url="https://x/1",
                 published_at=datetime(2026, 9, 1, tzinfo=timezone.utc), text="text one"),
        Document(id="d2", title="Results", source="bseindia.com", url="https://x/2",
                 published_at=datetime(2026, 9, 2, tzinfo=timezone.utc), text="text two")]


class Provider:
    async def fetch_for(self, candidate, limit=8):
        return list(DOCS)


class Model:
    enabled = True

    def __init__(self, reply=None):
        self.reply = reply or {"verdict": "approve", "summary": "ok", "matches_query": True,
                               "concerns": [], "algo_view": "fine"}
        self.prompts: list[str] = []

    async def complete_json(self, *, system, user, **_):
        self.prompts.append(user)
        return self.reply, 5


def _candidate(sector="Banking"):
    return Candidate(symbol="HDFCBANK", name="HDFC Bank", sector=sector, algo_rank=1,
                     probability=0.6, action="ACCUMULATE", conviction=62.0, reason="r")


def _judge(model, candidate, questions=()):
    agent = ResearchVerdictAgent(Provider(), llm_factory=lambda: model)
    return asyncio.run(agent.judge(candidate, "Beginner-safe · Banking", questions=questions))


def test_the_querys_research_questions_reach_the_model():
    model = Model()
    verdict = _judge(model, _candidate(), questions=("Is anything a first-time investor would regret?",))
    assert "QUESTIONS TO ANSWER" in model.prompts[0]
    assert "first-time investor" in model.prompts[0]
    assert "first-time investor" in " ".join(verdict.questions)


def test_a_bank_is_asked_about_the_metrics_no_feed_carries_and_told_not_to_score_them():
    model = Model()
    verdict = _judge(model, _candidate("Banking"))
    prompt = model.prompts[0]
    for metric in ("net interest margin", "NPA", "CASA"):
        assert metric in prompt, metric
    assert "do not estimate a number" in prompt.lower()
    assert any("NPA" in q for q in verdict.questions)


def test_a_sector_without_a_mapping_gets_no_invented_questions():
    model = Model()
    verdict = _judge(model, _candidate("Space Mining"))
    assert verdict.questions == [] and "QUESTIONS TO ANSWER" not in model.prompts[0]


def test_a_cited_mismatch_is_a_reject_even_if_the_model_called_it_a_flag():
    """The model says the documents show it is not what was asked for, and cites them: out."""
    raw = {"verdict": "flag", "summary": "it is a holding company, not a bank", "matches_query": False,
           "concerns": [{"claim": "The filings describe an investment holding company", "cites": ["d1"]}]}
    v = enforce_verdict(raw, {d.id: d for d in DOCS})
    assert v.verdict == "reject" and v.upgraded_from == "flag"
    assert v.concerns[0].cites == ["d1"]


def test_an_uncited_mismatch_is_only_a_flag():
    """Without evidence, 'not what was asked for' is an opinion: shown, never a removal."""
    raw = {"verdict": "reject", "summary": "not really a bank", "matches_query": False,
           "concerns": [{"claim": "Seems more like an NBFC", "cites": ["d9"]}]}
    v = enforce_verdict(raw, {d.id: d for d in DOCS})
    assert v.verdict == "flag" and v.downgraded_from == "reject" and v.uncited == ["Seems more like an NBFC"]


def test_an_approval_that_also_says_it_does_not_match_is_never_left_an_approval():
    raw = {"verdict": "approve", "summary": "fine", "matches_query": False, "concerns": []}
    assert enforce_verdict(raw, {d.id: d for d in DOCS}).verdict == "flag"


def test_a_matching_approval_is_unchanged():
    raw = {"verdict": "approve", "summary": "fine", "matches_query": True, "concerns": []}
    v = enforce_verdict(raw, {d.id: d for d in DOCS})
    assert v.verdict == "approve" and v.upgraded_from is None and v.downgraded_from is None


@pytest.mark.parametrize("query,fragment", [
    ("safe stocks for beginners", "first-time investor"),
    ("top 10 startups", "path to profitability"),
])
def test_the_route_sends_each_presets_questions_to_research(query, fragment, monkeypatch):
    """Through the running filtered route: the question comes from the concept the query named."""
    from fastapi.testclient import TestClient

    import alphadesk.api.app as app_module
    import alphadesk.api.filtered_routes as routes
    from alphadesk.adapters.mock_nse import MockNSEAdapter
    from alphadesk.security.auth import Role
    from alphadesk.services.filtered_top import VerdictCache

    class Dated(MockNSEAdapter):
        def listing_date(self, symbol):
            from datetime import date
            return date(2024, 1, 1) if symbol.startswith("NSE0") else date(1996, 1, 1)

    seen: list[tuple] = []

    class Agent:
        async def judge(self, candidate, reading_text, questions=()):
            seen.append(tuple(questions))
            from alphadesk.agents.research_verdict import Verdict
            return Verdict(symbol=candidate.symbol, verdict="approve", summary="ok")

    monkeypatch.setattr(app_module, "adapter", Dated(502))
    monkeypatch.setitem(app_module.STATE, "query_metrics", None)
    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: Agent())
    with TestClient(app_module.app, raise_server_exceptions=False) as client:
        email = "questions@example.com"
        client.post("/api/auth/register", json={"email": email, "password": "Str0ng!Passphrase42"})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        token = client.post("/api/auth/login", json={"email": email, "password": "Str0ng!Passphrase42"}
                            ).json()["access_token"]
        bus = app_module.STATE.get("bus")
        if bus is not None:
            bus.clear_rate_limits()
        out = client.post("/api/picks/filtered", json={"query": query},
                          headers={"Authorization": f"Bearer {token}"}).json()
    assert out["rows"], out.get("message")
    assert seen and all(any(fragment in q for q in qs) for qs in seen)
