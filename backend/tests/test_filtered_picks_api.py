"""POST /api/picks/filtered, through the running app (P-9).

The model is faked (a scripted research agent, no query LLM), so this proves the wiring and
the rules a caller sees: rows match the query and come in algorithm order, a rejected name is
replaced, a query that matches nothing still gets labelled closest matches, nothing is saved
as a published run, and no request is blocked by another. NOT verified against a real model.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
import alphadesk.api.filtered_routes as routes
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents.research_verdict import Concern, Verdict
from alphadesk.security.auth import Role
from alphadesk.services.filtered_top import VerdictCache

PASSWORD = "Str0ng!Passphrase42"


class ScriptedAgent:
    """Stands in for ResearchVerdictAgent: approves, or rejects chosen algorithm ranks."""

    def __init__(self, reject_ranks=(), unavailable=False):
        self.reject_ranks, self.unavailable, self.calls = set(reject_ranks), unavailable, []

    async def judge(self, candidate, reading_text, questions=()):
        self.calls.append(candidate.symbol)
        if self.unavailable:
            return Verdict(symbol=candidate.symbol, verdict="unavailable", summary="off")
        if candidate.algo_rank in self.reject_ranks:
            return Verdict(symbol=candidate.symbol, verdict="reject", summary="cited red flag",
                           concerns=[Concern("Auditor qualified the accounts", ["d1"])])
        return Verdict(symbol=candidate.symbol, verdict="approve", summary="fine")


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 502)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="module")
def headers(client):
    email = "filtered@example.com"
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    service = app_module.STATE["auth"]
    service.users[service._by_email[email]].role = Role.ADMIN
    token = client.post("/api/auth/login", json={"email": email, "password": PASSWORD}
                        ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, client):
    """No real model, a fresh cache, and no rate-limit carry-over between tests."""
    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)           # keyword parser only
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()


def _agent(monkeypatch, **kw):
    agent = ScriptedAgent(**kw)
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: agent)
    return agent


def _post(client, headers, query="top 10 chemical companies"):
    return client.post("/api/picks/filtered", json={"query": query}, headers=headers)


def test_the_route_requires_authentication(client):
    assert client.post("/api/picks/filtered", json={"query": "chemical"}).status_code == 401


def test_a_bad_query_is_refused_with_the_error_envelope(client, headers):
    for body in ({"query": ""}, {"query": "x" * 500}, {}):
        res = client.post("/api/picks/filtered", json=body, headers=headers)
        assert res.status_code == 422 and res.json()["error"]["code"] == "validation_error"


def test_every_row_is_a_real_chemical_company_in_the_algorithms_order(client, headers, monkeypatch):
    _agent(monkeypatch)
    out = _post(client, headers).json()

    universe = {u["symbol"]: u for u in app_module.adapter.universe()}
    assert out["status"] == "ok" and len(out["rows"]) == 10
    assert all(universe[r["symbol"]]["sector"] == "Chemicals" for r in out["rows"])
    assert [r["algo_rank"] for r in out["rows"]] == sorted(r["algo_rank"] for r in out["rows"])
    assert out["read_as"]["text"] == "Chemicals" and out["label"].startswith("Top 10")
    assert all(r["research"]["verdict"] == "approve" and r["action"] for r in out["rows"])


def test_a_rejected_name_is_replaced_and_every_verdict_is_stored(client, headers, monkeypatch):
    agent = _agent(monkeypatch, reject_ranks={2, 4, 6})
    store = app_module.STATE["store"]
    before = len(store.research_verdicts)
    out = _post(client, headers).json()

    assert len(out["rows"]) == 10
    assert sorted(r["algo_rank"] for r in out["rejected"]) == [2, 4, 6]
    assert all(r["concerns"][0]["cites"] for r in out["rejected"])
    assert not {2, 4, 6} & {r["algo_rank"] for r in out["rows"]}
    assert len(store.research_verdicts) - before == len(agent.calls)


def test_a_repeat_request_makes_no_new_research_calls(client, headers, monkeypatch):
    agent = _agent(monkeypatch)
    _post(client, headers)
    calls = len(agent.calls)
    out = _post(client, headers).json()
    assert len(agent.calls) == calls and out["meta"]["cache_hits"] > 0


def test_with_research_unavailable_the_ranked_list_is_still_returned(client, headers, monkeypatch):
    _agent(monkeypatch, unavailable=True)
    out = _post(client, headers).json()
    assert len(out["rows"]) == 10 and out["meta"]["research_available"] is False
    assert "research unavailable" in out["label"].lower()


def test_a_size_query_with_no_classification_returns_labelled_closest_matches(client, headers, monkeypatch):
    """When the size bands are unavailable (no cut-offs, or an expired list), 'mid-tier' cannot be
    satisfied: the main list is empty and says why, and the closest real matches are a separate
    labelled section. (With the stored AMFI cut-offs, mid-tier works: test_size_bands.py.)"""
    from alphadesk.services.query_reader import SizeBands

    monkeypatch.setitem(app_module.STATE, "size_bands", SizeBands())
    agent = _agent(monkeypatch)
    out = _post(client, headers, "top 10 chemical mid-tier companies").json()

    assert out["status"] == "no_exact_match" and out["rows"] == []
    assert out["closest"]["emptied_by"] == "size"
    option = out["closest"]["options"][0]
    assert option["dropped"] == "size" and option["count"] >= 10
    assert "size" in out["message"] and out["read_as"]["filters"]["size"] == "mid"
    assert agent.calls == []


def _with_psu_list(monkeypatch, psu):
    """Swap DIPAM's list and drop the cached metrics walk, so the next query merges with it."""
    monkeypatch.setitem(app_module.STATE, "psu_list", psu)
    monkeypatch.delitem(app_module.STATE, "query_metrics", raising=False)


def test_with_dipams_list_missing_a_psu_query_says_ownership_is_unavailable_not_zero_psus(
        client, headers, monkeypatch, tmp_path):
    """None is not 0: a missing list must not come back as an empty '0 PSUs' answer. The main list
    is empty, says ownership is unavailable, and nothing is researched."""
    from alphadesk.data.psu_list import load_psu_list

    _with_psu_list(monkeypatch, load_psu_list(tmp_path / "missing.json"))
    agent = _agent(monkeypatch)
    out = _post(client, headers, "psu stocks").json()

    assert out["status"] == "no_exact_match" and out["rows"] == []
    assert out["closest"]["emptied_by"] == "ownership"
    assert out["unavailable"]["filter"] == "ownership"
    assert "not available" in out["unavailable"]["reason"] and "DIPAM" in out["message"]
    assert "No stock" not in out["message"] and "No exact match" not in out["label"]
    assert agent.calls == []


def test_a_psu_query_lists_only_dipams_companies_and_each_row_cites_dipam_with_the_date(
        client, headers, monkeypatch):
    """Through the app: the walk merges DIPAM's list into every row, so with no model tags at all
    a PSU query still finds the listed CPSEs - and each row says the claim is DIPAM's, and when."""
    from datetime import date

    from alphadesk.data.psu_list import load_psu_list

    psu = load_psu_list(today=date(2026, 10, 14))
    _with_psu_list(monkeypatch, psu)
    _agent(monkeypatch)
    out = _post(client, headers, "psu stocks").json()

    assert out["rows"], out["message"]
    for row in out["rows"]:
        assert row["symbol"] in psu.by_symbol
        assert row["ownership"]["class"] == "psu"
        assert "DIPAM" in row["ownership"]["source"] and "2026-10-14" in row["ownership"]["source"]


def test_a_query_that_means_nothing_still_gets_an_answer(client, headers, monkeypatch):
    _agent(monkeypatch)
    out = _post(client, headers, "xyzzy plugh").json()
    assert out["status"] == "no_exact_match" and out["rows"] == [] and out["message"]


def test_a_filtered_result_is_never_saved_as_a_published_run(client, headers, monkeypatch):
    _agent(monkeypatch)
    store = app_module.STATE["store"]
    runs_before, last_before = len(store.runs), app_module.STATE["last_cycle"]
    broadcasts = []

    async def record(channel, payload, user_id=None):
        broadcasts.append(channel)

    monkeypatch.setattr(app_module, "_ws_broadcast", record)
    _post(client, headers)

    assert len(store.runs) == runs_before and app_module.STATE["last_cycle"] is last_before
    assert "picks.updated" not in broadcasts


def test_a_filtered_request_is_not_blocked_by_a_running_cycle(client, headers, monkeypatch):
    """The published run's lock guards a write; a filtered read writes nothing."""
    _agent(monkeypatch)
    app_module.STATE["running"] = True
    try:
        assert _post(client, headers).status_code == 200
    finally:
        app_module.STATE["running"] = False


def test_a_dead_database_does_not_fail_the_request(client, headers, monkeypatch):
    _agent(monkeypatch)

    async def down(rows):
        raise ConnectionError("db down")

    monkeypatch.setattr(app_module.STATE["store"], "save_research_verdicts", down)
    assert _post(client, headers).status_code == 200


def test_when_the_time_budget_runs_out_the_answer_is_partial_then_completes(client, headers, monkeypatch):
    _agent(monkeypatch, reject_ranks={1, 2, 3, 4, 5, 6})
    monkeypatch.setattr(routes.settings, "research_time_budget_s", 0.0)
    broadcasts = []

    async def record(channel, payload, user_id=None):
        broadcasts.append((channel, payload))

    monkeypatch.setattr(app_module, "_ws_broadcast", record)
    first = _post(client, headers).json()
    assert first["status"] == "partial" and first["meta"]["pending"] > 0
    assert "still being researched" in first["label"]

    deadline = time.time() + 15
    final = first
    while final["status"] != "ok" and time.time() < deadline:
        time.sleep(0.2)
        final = client.get(f"/api/picks/filtered/{first['request_id']}", headers=headers).json()

    assert final["status"] == "ok" and len(final["rows"]) == 10
    assert any(c == "research.ready" and p["request_id"] == first["request_id"] for c, p in broadcasts)


def test_an_unknown_request_id_is_a_404(client, headers):
    res = client.get("/api/picks/filtered/not-a-request", headers=headers)
    assert res.status_code == 404 and res.json()["error"]["code"] == "not_found"


# ------------------------------------------------------------------- isolation


def _second_user(client):
    email = "filtered-b@example.com"
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    token = client.post("/api/auth/login", json={"email": email, "password": PASSWORD}
                        ).json()["access_token"]
    service = app_module.STATE["auth"]
    return {"Authorization": f"Bearer {token}"}, service.users[service._by_email[email]].id


def _first_user_id():
    service = app_module.STATE["auth"]
    return service.users[service._by_email["filtered@example.com"]].id


def test_one_user_cannot_read_anothers_filtered_result(client, headers, monkeypatch):
    """Filtered results had no owner: any signed-in user holding (or guessing) a request id could
    read someone else's query and the names they were shown."""
    _agent(monkeypatch)
    first = _post(client, headers).json()
    other_headers, _ = _second_user(client)

    assert client.get(f"/api/picks/filtered/{first['request_id']}", headers=headers).status_code == 200
    stolen = client.get(f"/api/picks/filtered/{first['request_id']}", headers=other_headers)
    assert stolen.status_code == 404, "not 403: a 403 would confirm the id exists"
    assert stolen.json()["error"]["code"] == "not_found"


def test_the_research_ready_event_goes_only_to_the_user_who_asked(client, headers, monkeypatch):
    _agent(monkeypatch, reject_ranks={1, 2, 3, 4, 5, 6})
    monkeypatch.setattr(routes.settings, "research_time_budget_s", 0.0)
    sent = []

    async def record(channel, payload, user_id=None):
        sent.append((channel, payload, user_id))

    monkeypatch.setattr(app_module, "_ws_broadcast", record)
    first = _post(client, headers).json()
    deadline = time.time() + 15
    while not any(c == "research.ready" for c, _, _ in sent) and time.time() < deadline:
        time.sleep(0.2)

    ready = [(p, u) for c, p, u in sent if c == "research.ready"]
    assert ready and ready[0][0]["request_id"] == first["request_id"]
    assert ready[0][1] == _first_user_id(), "an unaddressed broadcast would reach every connected user"


def test_the_event_does_not_carry_the_result_itself(client, headers, monkeypatch):
    """The payload is a pointer; the result must still be fetched through the ownership check."""
    _agent(monkeypatch, reject_ranks={1, 2, 3, 4, 5, 6})
    monkeypatch.setattr(routes.settings, "research_time_budget_s", 0.0)
    sent = []

    async def record(channel, payload, user_id=None):
        sent.append((channel, payload))

    monkeypatch.setattr(app_module, "_ws_broadcast", record)
    _post(client, headers)
    deadline = time.time() + 15
    while not any(c == "research.ready" for c, _ in sent) and time.time() < deadline:
        time.sleep(0.2)
    payload = next(p for c, p in sent if c == "research.ready")
    assert set(payload) <= {"request_id", "kind"}


# ------------------------------------------------- restart, and per-user storage (G8)


def test_after_a_restart_a_repeat_query_still_makes_no_research_calls(client, headers, monkeypatch):
    """The verdict cache was in-process only. Rebuild it from the stored verdicts, as startup does,
    and the same question must again cost nothing."""
    agent = _agent(monkeypatch)
    first = _post(client, headers).json()
    assert first["rows"] and agent.calls

    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))     # "restart"
    loaded = asyncio.run(routes.rehydrate_cache(app_module.STATE["store"]))
    assert loaded > 0

    before = len(agent.calls)
    again = _post(client, headers).json()
    assert len(agent.calls) == before, "a rehydrated verdict must be reused"
    assert again["meta"]["cache_hits"] > 0 and len(again["rows"]) == len(first["rows"])
    # and the reused verdicts still carry their cited sources
    assert all("verdict" in r["research"] for r in again["rows"])


def test_one_users_queries_cannot_evict_anothers_results(client, headers, monkeypatch):
    """Runs were one shared list of 50: a busy user pushed everyone else's results out."""
    _agent(monkeypatch)
    monkeypatch.setattr(routes, "MAX_RUNS_PER_USER", 3)
    mine = _post(client, headers).json()["request_id"]
    other_headers, _ = _second_user(client)
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    other = client.post("/api/picks/filtered", json={"query": "top 10 chemical companies"},
                        headers=other_headers)
    other_id = other.json()["request_id"]
    for _ in range(4):
        bus and bus.clear_rate_limits()
        _post(client, headers)

    assert client.get(f"/api/picks/filtered/{mine}", headers=headers).status_code == 404, \
        "my oldest run is evicted by my OWN newer ones"
    assert client.get(f"/api/picks/filtered/{other_id}", headers=other_headers).status_code == 200, \
        "the other user's run must survive my activity"


def test_the_per_user_cap_is_enforced(client, headers, monkeypatch):
    _agent(monkeypatch)
    monkeypatch.setattr(routes, "MAX_RUNS_PER_USER", 2)
    ids = []
    for _ in range(4):
        bus = app_module.STATE.get("bus")
        bus and bus.clear_rate_limits()
        res = _post(client, headers)
        assert res.status_code == 200, res.json()
        ids.append(res.json()["request_id"])
    alive = [i for i in ids if client.get(f"/api/picks/filtered/{i}", headers=headers).status_code == 200]
    assert alive == ids[-2:]


def test_a_correction_replaces_one_filter_and_marks_it_as_the_users(client, headers, monkeypatch):
    """The headline failure: the reader turns 'banks' into the wrong sector and the user has no way
    to fix it except retyping and hoping. A correction replaces exactly the named filter, keeps the
    rest, and says the user supplied it."""
    _agent(monkeypatch)
    universe = {u["symbol"]: u for u in app_module.adapter.universe()}
    first = _post(client, headers, "top 10 chemical companies").json()
    assert first["read_as"]["filters"]["sectors"] == ["Chemicals"]
    assert "Banking" in first["options"]["sectors"] and first["options"]["sizes"] == ["large", "mid", "small"]

    fixed = client.post("/api/picks/filtered", headers=headers, json={
        "query": "top 10 chemical companies", "correct": {"sector": "Banking"}}).json()
    assert fixed["read_as"]["filters"]["sectors"] == ["Banking"]
    assert fixed["read_as"]["sources"]["sectors"] == "user"
    assert fixed["rows"] and all(universe[r["symbol"]]["sector"] == "Banking" for r in fixed["rows"])

    dropped = client.post("/api/picks/filtered", headers=headers, json={
        "query": "top 10 chemical mid cap companies", "correct": {"drop": ["size"]}}).json()
    assert dropped["read_as"]["filters"]["size"] is None
    assert dropped["read_as"]["filters"]["sectors"] == ["Chemicals"]


def test_a_correction_cannot_invent_a_sector(client, headers, monkeypatch):
    """A corrected sector must be one that exists; anything else is refused, not searched."""
    _agent(monkeypatch)
    res = client.post("/api/picks/filtered", headers=headers, json={
        "query": "chemical companies", "correct": {"sector": "Unobtainium"}})
    assert res.status_code == 422


def _profile_scores(out):
    return [r["profile_score"] for r in out["rows"]]


def test_a_size_query_is_ordered_by_the_bands_profile_not_by_the_rankers_probability(
        client, headers, monkeypatch):
    """The headline failure (H1, H7): 'top 10 mid tier' returned mid caps in the order of a
    technical score that ignores what makes a mid cap good. The order must be the profile's."""
    _agent(monkeypatch)
    out = _post(client, headers, "top 10 mid tier companies").json()
    scores = _profile_scores(out)

    assert out["pipeline"]["order_by"] == "profile_score" and out["pipeline"]["size_band"] == "mid"
    assert "mid" in out["ranked_for"] and len(out["rows"]) >= 5
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)
    probabilities = [r["probability"] for r in out["rows"]]
    assert probabilities != sorted(probabilities, reverse=True), (
        "the rows are in the ranker's order: the profile changed nothing")


def test_a_plain_sector_query_is_ordered_by_its_sector_sleeves_not_the_ranker(
        client, headers, monkeypatch):
    """'top 10 chemical' was in the ranker's order (~99% technical, H1): the chemical sleeves never
    touched it. Through the app it must now be ordered by profile score over those sleeves."""
    _agent(monkeypatch)
    out = _post(client, headers).json()
    scores = _profile_scores(out)
    assert out["pipeline"]["order_by"] == "profile_score"
    assert out["ranked_for"] == "default weights, Chemicals sector sleeves"
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)


def test_a_query_spanning_sleeve_groups_keeps_the_rankers_order_and_shows_no_profile_score(
        client, headers, monkeypatch):
    """Pharma and hospitals have different sleeves; no one set fits 'healthcare', so the ranker
    keeps the order and no profile score is shown as if it ranked them."""
    _agent(monkeypatch)
    out = _post(client, headers, query="top healthcare stocks").json()
    probabilities = [r["probability"] for r in out["rows"]]
    assert out["pipeline"]["order_by"] == "ranker" and out["ranked_for"] == "default weights"
    assert probabilities == sorted(probabilities, reverse=True)
    assert set(_profile_scores(out)) == {None}


def test_a_tilt_word_reorders_the_same_names_and_says_how(client, headers, monkeypatch):
    _agent(monkeypatch)
    plain = _post(client, headers, "top 10 chemical companies").json()
    tilted = _post(client, headers, "top 10 chemical growth companies").json()
    assert tilted["ranked_for"] == "default weights, Chemicals sector sleeves, tilted to growth"
    assert tilted["pipeline"]["tilts"] == ["tilt.growth"]
    assert [r["symbol"] for r in tilted["rows"]] != [r["symbol"] for r in plain["rows"]]
    scores = _profile_scores(tilted)
    assert scores == sorted(scores, reverse=True)


def test_intraday_is_refused_and_nothing_is_researched_or_listed(client, headers, monkeypatch):
    agent = _agent(monkeypatch)
    out = _post(client, headers, "intraday stocks for today").json()
    assert out["status"] == "refused" and out["rows"] == [] and out["closest"]["options"] == []
    assert "daily data only" in out["message"] and out["label"].startswith("Not supported")
    assert agent.calls == []


def test_a_gate_marks_a_name_avoid_but_never_moves_it(client, headers, monkeypatch):
    """Gates label; they do not reorder (§5b rule 10). Small caps in the mock include illiquid names:
    they stay at their profile-score position and say why."""
    _agent(monkeypatch)
    out = _post(client, headers, "top 10 small cap companies").json()
    avoided = [r for r in out["rows"] if r["action"] == "AVOID"]

    assert avoided, "the mock's small caps include names too illiquid for the gate"
    assert all("small-cap gate" in r["reason"] and "illiquid" in r["reason"] for r in avoided)
    assert "size_gate:small" in out["pipeline"]["gates"]
    scores = _profile_scores(out)
    assert scores == sorted(scores, reverse=True), "an AVOID row was moved out of profile order"


def test_the_same_query_routes_to_the_same_pipeline_hash(client, headers, monkeypatch):
    _agent(monkeypatch)
    a = _post(client, headers, "top 10 mid tier companies").json()["pipeline"]
    b = _post(client, headers, "top 10 mid tier companies").json()["pipeline"]
    assert a["pipeline_hash"] == b["pipeline_hash"] and a["plan_hash"] == b["plan_hash"]


def test_a_startup_query_lists_only_recent_listings_ordered_by_the_startup_profile(
        client, headers, monkeypatch):
    """H13 through the running app, with a feed that HAS listing dates (the plain mock has none)."""
    from datetime import date

    from alphadesk.adapters.mock_nse import MockNSEAdapter

    class Dated(MockNSEAdapter):
        RECENT: set = set()

        def listing_date(self, symbol):
            return date(2024, 1, 1) if symbol in self.RECENT else date(1996, 1, 1)

    adapter = Dated(502)
    Dated.RECENT = {u["symbol"] for u in adapter.universe() if u["sector"] == "IT"}
    monkeypatch.setattr(app_module, "adapter", adapter)
    monkeypatch.setitem(app_module.STATE, "query_metrics", None)
    _agent(monkeypatch)

    out = _post(client, headers, "top 10 startups").json()
    assert out["pipeline"]["preset"] == "preset.startup" and out["ranked_for"] == "startup profile"
    assert out["rows"] and {r["symbol"] for r in out["rows"]} <= Dated.RECENT
    scores = _profile_scores(out)
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)
    assert "cash_runway_quarters" in {d["feature"] for d in out["trace"]["dropped_features"]}
    assert "Recently listed" in out["read_as"]["text"]


def test_a_reject_citing_a_wrong_listing_year_cannot_remove_a_name_whose_listing_age_the_code_verified(
        client, headers, monkeypatch):
    """The 2026-10-13 failure: research 'rejected' PB Fintech (a 2021 IPO) as 'listed in 2010' and
    HDB Financial (2025) as 'listed in 2016', each with a citation, and both names were removed from a
    startup list the code had already checked. Research must not re-judge the listing date: the name
    stays, flagged, with the disputed claim kept visibly as overruled. A reject about something the
    code cannot check (a demerger) still removes its name."""
    from datetime import date

    from alphadesk.adapters.mock_nse import MockNSEAdapter

    class Dated(MockNSEAdapter):
        RECENT: set = set()

        def listing_date(self, symbol):
            return date(2024, 1, 1) if symbol in self.RECENT else date(1996, 1, 1)

    class WrongYear(ScriptedAgent):
        seen: dict = {}

        async def judge(self, candidate, reading_text, questions=()):
            self.seen[candidate.symbol] = dict(candidate.verified)
            if candidate.algo_rank == 1:
                return Verdict(symbol=candidate.symbol, verdict="reject", matches_query=False,
                               summary="not recently listed",
                               concerns=[Concern("The company was listed in 2010, not within the "
                                                 "last 5 years", ["d1"])])
            if candidate.algo_rank == 2:
                return Verdict(symbol=candidate.symbol, verdict="reject", matches_query=False,
                               summary="a demerger",
                               concerns=[Concern("Listed through the demerger of a 1980s business",
                                                 ["d1"], "listing_route")])
            return await super().judge(candidate, reading_text, questions)

    adapter = Dated(502)
    Dated.RECENT = {u["symbol"] for u in adapter.universe() if u["sector"] == "IT"}
    monkeypatch.setattr(app_module, "adapter", adapter)
    monkeypatch.setitem(app_module.STATE, "query_metrics", None)
    agent = WrongYear()
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: agent)

    out = _post(client, headers, "top 10 startups").json()
    by_rank = {r["algo_rank"]: r for r in out["rows"]}
    first = by_rank[1]
    assert agent.seen[first["symbol"]]["listing_date"] == "2024-01-01"   # research was told
    assert first["research"]["verdict"] == "flag"
    assert first["research"]["downgrade_reason"] == "contradicts a verified fact"
    assert first["research"]["overruled"][0]["fact"] == "listing_date"
    rejected = {r["symbol"] for r in out["rejected"]}
    assert first["symbol"] not in rejected
    assert 2 not in by_rank and len(rejected) == 1                      # the demerger reject stands


def test_a_startup_query_on_a_feed_without_listing_dates_is_empty_and_says_so(
        client, headers, monkeypatch):
    monkeypatch.setitem(app_module.STATE, "query_metrics", None)
    _agent(monkeypatch)
    out = _post(client, headers, "top 10 startups").json()
    assert out["status"] == "no_exact_match" and out["rows"] == []
    assert "listing date" in out["message"]
    assert out["pipeline"]["unavailable"][0]["id"] == "preset.startup"


def _no_technical_features(monkeypatch):
    import alphadesk.services.cycle as cycle_module
    blank = dict.fromkeys(("expected_reversion", "rsi14", "resistance_gap_atr",
                           "adx_trend_confirmed", "volume_ratio"))
    monkeypatch.setattr(cycle_module.technical_tilts_mod, "technical_features", lambda f: dict(blank))


@pytest.mark.parametrize("query,sector,tilt,sleeve", [
    ("oversold auto stocks", "Auto", "tilt.contrarian", "reversion"),
    ("breakout FMCG stocks for swing trading", "FMCG", "tilt.breakout", "breakout"),
])
def test_a_technical_tilt_orders_the_list_by_its_own_price_features(
        client, headers, monkeypatch, query, sector, tilt, sleeve):
    """H17 through the running app. The failure it guards: the tilt is read and reported, but the
    list is ordered without its features (the cycle never computes them). Proof both ways: with the
    features the names are in profile-score order under a 60% technical sleeve, none of whose
    features was dropped; with the features blanked, no name can be ranked at all."""
    _agent(monkeypatch)
    out = _post(client, headers, query).json()
    universe = {u["symbol"]: u for u in app_module.adapter.universe()}
    assert out["pipeline"]["tilts"] == [tilt] and out["pipeline"]["order_by"] == "profile_score"
    assert out["ranked_for"] == f"default weights, {sector} sector sleeves, tilted to {tilt.split('.')[1]}"
    assert out["rows"] and all(universe[r["symbol"]]["sector"] == sector for r in out["rows"])
    scores = _profile_scores(out)
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)
    # The tilt's declared weight; the applied one also carries the momentum volatility scaling (H26).
    assert out["profile"]["weights"][sleeve] == pytest.approx(0.6)
    from alphadesk.algo.profiles import DEFAULT_SLEEVES
    assert not set(DEFAULT_SLEEVES[sleeve]) & {d["feature"] for d in out["trace"]["dropped_features"]}

    _no_technical_features(monkeypatch)
    blind = _post(client, headers, query).json()
    assert blind["rows"] == []
    assert any("insufficient data" in (u.get("reason") or "") for u in blind["unrankable"])


def test_a_turnaround_query_lists_only_names_whose_accounts_turned(client, headers, monkeypatch):
    """H17 through the running app, on a feed with three years of statements for a few IT names
    (the plain mock has two, so an F-score change is never measurable there). Every listed name
    passed a measured test; the rest are excluded with the reason, not ranked lower."""
    from alphadesk.adapters.mock_nse import MockNSEAdapter

    base = {"total_assets": 1000.0, "current_liabilities": 250.0, "total_liabilities": 400.0,
            "total_equity": 600.0, "retained_earnings": 400.0, "ebit": 10.0, "sga": 100.0,
            "receivables": 150.0, "net_ppe": 300.0, "depreciation": 30.0}
    earlier = {**base, "net_income": 50.0, "cash_flow_ops": 60.0, "long_term_debt": 200.0,
               "current_assets": 400.0, "current_liabilities": 200.0, "shares_outstanding": 100.0,
               "gross_profit": 300.0, "revenue": 1000.0}
    bad = {**base, "net_income": -20.0, "cash_flow_ops": -10.0, "long_term_debt": 300.0,
           "current_assets": 300.0, "shares_outstanding": 110.0, "gross_profit": 200.0,
           "revenue": 900.0}
    turned = {**base, "net_income": 40.0, "cash_flow_ops": 60.0, "long_term_debt": 250.0,
              "current_assets": 350.0, "current_liabilities": 200.0, "shares_outstanding": 110.0,
              "gross_profit": 270.0, "revenue": 1000.0}

    class ThreeYears(MockNSEAdapter):
        TURNED: set = set()

        def financials(self, symbol):
            if symbol in self.TURNED:
                return {"current": dict(turned), "previous": dict(bad), "earlier": dict(earlier),
                        "results_date": None}
            return super().financials(symbol)

    adapter = ThreeYears(502)
    it = sorted(u["symbol"] for u in adapter.universe() if u["sector"] == "IT")
    ThreeYears.TURNED = set(it[:6])
    monkeypatch.setattr(app_module, "adapter", adapter)
    monkeypatch.setitem(app_module.STATE, "query_metrics", None)
    _agent(monkeypatch)

    out = _post(client, headers, "turnaround IT stocks").json()
    assert out["pipeline"]["preset"] == "preset.turnaround"
    assert out["ranked_for"] == "turnaround profile"
    assert out["rows"] and {r["symbol"] for r in out["rows"]} <= ThreeYears.TURNED
    scores = _profile_scores(out)
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)
    excluded = [u for u in out["unrankable"] if "not a turnaround" in (u.get("reason") or "")]
    earlier_stage = {u["symbol"] for u in out["unrankable"] if u.get("stage") == "data"}
    assert {u["symbol"] for u in excluded} == set(it) - ThreeYears.TURNED - earlier_stage
    assert len(excluded) > 10
    assert all("F-score change cannot be measured" in u["reason"] for u in excluded)


def test_a_row_whose_ebit_is_padded_by_other_income_says_so(client, headers, monkeypatch):
    """NAUKRI's EBIT margin read 65% because Yahoo's EBIT carries investment gains. Wired, not just
    written: a chemical name whose filed operating income is half its EBIT must carry the flag in
    the API rows, and a name with no operating-income line must not (unmeasured is not flagged)."""
    _agent(monkeypatch)
    adapter = app_module.adapter
    first = _post(client, headers).json()["rows"]
    padded = first[0]["symbol"]
    real = adapter.financials

    def financials(symbol):
        out = real(symbol)
        if symbol == padded and out.get("current"):
            cur = dict(out["current"])
            cur["operating_income"] = cur["ebit"] / 2.0          # other income = 100% of op. profit
            out = {**out, "current": cur}
        return out

    monkeypatch.setattr(adapter, "financials", financials)
    rows = {r["symbol"]: r for r in _post(client, headers).json()["rows"]}
    assert any("other income is 100% of operating profit" in f for f in rows[padded]["flags"])
    others = [f for s, r in rows.items() if s != padded for f in r["flags"]]
    assert not any(f.startswith("other income") for f in others)


def test_the_ranking_panel_says_when_pharma_quality_rests_on_gross_margin_alone(
        client, headers, monkeypatch):
    """On Yahoo, ROCE is never measured and ROE almost never for pharma. Through the app, the trace
    the 'How this was ranked' panel reads must carry that sentence."""
    _agent(monkeypatch)
    adapter = app_module.adapter
    real = adapter.fundamentals
    monkeypatch.setattr(adapter, "fundamentals",
                        lambda s: {**real(s), "roce": None, "roe": None})
    out = _post(client, headers, "top pharma stocks").json()
    assert out["pipeline"]["order_by"] == "profile_score"
    texts = [t["text"] for t in out["trace"].get("thin_sleeves", [])]
    assert "Pharma quality rests on gross margin alone (roce, roe not measured)" in texts


def test_each_row_carries_contributions_that_add_up_to_its_profile_score(client, headers, monkeypatch):
    """The 'why ranked here' breakdown, through the app: per row, the sleeve contributions sum to
    the score the list was ordered by. Under the ranker order there is no profile score to explain."""
    _agent(monkeypatch)
    out = _post(client, headers, "top pharma stocks").json()
    assert out["pipeline"]["order_by"] == "profile_score" and out["rows"]
    for row in out["rows"]:
        total = sum(p["contribution"] for p in row["contributions"])
        assert abs(total - row["profile_score"]) <= 0.05 + 1e-9, row["symbol"]   # score is 1 dp
    ranker = _post(client, headers, "top healthcare stocks").json()
    assert ranker["pipeline"]["order_by"] == "ranker"
    assert all(row["contributions"] == [] for row in ranker["rows"])


def test_a_small_cap_query_scores_quality_as_quality_minus_junk(client, headers, monkeypatch):
    """H23 wired, not just written: through the app, a non-bank small cap's quality sleeve is made
    of the QMJ components, and they were measured (a contribution exists for them)."""
    _agent(monkeypatch)
    out = _post(client, headers, "top small cap stocks").json()
    assert out["pipeline"]["order_by"] == "profile_score", out["pipeline"]
    quality = [m["feature"] for r in out["rows"] if r["sector"] not in ("Banking", "Financials")
               for p in r["contributions"] if p["sleeve"] == "quality" for m in p["measures"]]
    assert quality and all(f.startswith("qmj_") for f in quality), quality


def test_the_momentum_weight_is_volatility_scaled_through_the_app(client, headers, monkeypatch):
    """H26 wired: a profile-ordered answer carries the momentum scaling it used, and the applied
    momentum weight is the declared one times that multiplier, renormalised (weights sum to 1)."""
    _agent(monkeypatch)
    out = _post(client, headers, "top pharma stocks").json()
    t = out["trace"]
    ms = t["momentum_scaling"]
    assert ms is not None and ms["factor_days"] > 0
    applied, declared = t["sleeve_weights"], out["profile"]["weights"]
    assert abs(sum(applied.values()) - 1.0) < 1e-9
    m = ms["multiplier"]
    assert m is not None, ms                                  # the mock has a year of factor history
    scaled = {k: w * (m if k == "momentum" else 1.0) for k, w in declared.items()}
    total = sum(scaled.values())
    assert abs(applied["momentum"] - scaled["momentum"] / total) < 1e-9


def test_every_profile_ranked_row_carries_its_bootstrap_rank_range(client, headers, monkeypatch):
    """H27 wired: 'rank 3' alone overstates what the ranking knows. Every profile-ordered row
    carries its scored position and a range around it; the list stays in score order."""
    _agent(monkeypatch)
    out = _post(client, headers, "top pharma stocks").json()
    assert out["pipeline"]["order_by"] == "profile_score"
    assert out["trace"]["rank_range"]["percentiles"] == [5, 95]
    rows = out["rows"]
    assert rows
    ranks = [r["profile_rank"] for r in rows]
    assert ranks == sorted(ranks)
    for r in rows:
        lo, hi = r["rank_range"]
        assert 1 <= lo <= hi <= out["trace"]["scored"], r


def test_the_ranking_panel_says_debt_to_ebitda_is_not_net_debt(client, headers, monkeypatch):
    """Utilities are ranked on debt/EBITDA built from long-term debt alone (no feed has cash). A
    reader comparing it with a broker's net-debt figure would be misled unless the panel says so."""
    _agent(monkeypatch)
    out = _post(client, headers, "top power stocks").json()
    assert out["pipeline"]["order_by"] == "profile_score"
    texts = [c["text"] for c in out["trace"].get("caveats", [])]
    assert any(t.startswith("debt/EBITDA uses long-term debt only") for t in texts), out["trace"]
    pharma = _post(client, headers, "top pharma stocks").json()       # not scored there: not said
    assert not pharma["trace"].get("caveats")
