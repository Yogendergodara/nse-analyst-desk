"""A beginner ("starter", "safe") list holds only names that pass EVERY deterministic safety check
(NEXT_FIXES P-5 and its definition of done: "Starter returns only names that pass every safety
filter").

What can break and would matter: a company with bad books shown to a first-time investor - even
labelled AVOID - because the beginner rules checked Altman but not Beneish, or because a vetoed name
stays in place under its gate label; a company whose manipulation screen could not be computed
treated as clean; and the change leaking into other queries, where a vetoed name must still be
shown as AVOID.

Synthetic bad-books fixtures only (ZZINSOLV: distressed; ZZAGGRES: aggressive accounting). They are
the whole mock "Industrials" sector, so the queries are corrected to that sector. Through the API.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
import alphadesk.api.filtered_routes as routes
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.agents.research_verdict import Verdict
from alphadesk.algo import presets as presets_mod
from alphadesk.services import cycle as cycle_mod
from alphadesk.services.filtered_top import VerdictCache

PASSWORD = "Str0ng!Passphrase42"
FIXTURES = ("ZZINSOLV", "ZZAGGRES")
REAL_CHECK = presets_mod.beginner_check


class Approve:
    async def judge(self, candidate, reading_text, questions=()):
        return Verdict(symbol=candidate.symbol, verdict="approve", summary="fine")


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 502)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="module")
def headers(client):
    email = "beginner-safety@example.com"
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    token = client.post("/api/auth/login", json={"email": email, "password": PASSWORD}
                        ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: Approve())
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=3600))
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()


def _only_the_books_decide(monkeypatch):
    """Hold the NON-forensic beginner rules (volatility, liquidity, beta) at passing values, so the
    accounting checks and the gates are the only thing that can remove a name. Without this the
    two-name set always has one name above its own median volatility, and a test could pass for the
    wrong reason. The Altman and Beneish inputs are the real ones."""
    def check(facts):
        return REAL_CHECK({**facts, "forecast_vol": 1.0, "vol_median": 2.0,
                           "illiquidity_percentile": 0.0, "beta": 0.5})
    monkeypatch.setattr(cycle_mod.presets_mod, "beginner_check", check)


def _ask(client, headers, query):
    response = client.post("/api/picks/filtered", headers=headers,
                           json={"query": query, "correct": {"sector": "Industrials"}})
    assert response.status_code == 200, response.text[:300]
    return response.json()


def _left_out(out):
    return {n["symbol"]: n for n in (out["left_out_for_safety"] or {}).get("names", [])}


@pytest.mark.parametrize("symbol", FIXTURES)
def test_a_red_flag_company_never_appears_in_a_beginner_list(client, headers, monkeypatch, symbol):
    """NEXT_FIXES P-5's test: 'A stock with an accounting red flag never appears in the starter
    list, however high its momentum.' Not as a pick and not as AVOID: it is left out, counted, and
    named in the safety section with the check that failed."""
    _only_the_books_decide(monkeypatch)
    out = _ask(client, headers, "starter stocks")

    assert symbol not in {r["symbol"] for r in out["rows"]}
    left = _left_out(out)
    assert symbol in left and left[symbol]["kind"] == "failed"
    assert {"altman", "beneish"} & set(left[symbol]["checks"]), left[symbol]
    assert out["left_out_for_safety"]["failed"] >= 1


def test_a_vetoed_name_is_left_out_even_when_every_beginner_rule_passes(client, headers, monkeypatch):
    """Any safety gate counts, not only the beginner rules: with the rules forced to pass, the
    always-on accounting veto (two independent screens agree) must still keep both fixtures out of
    a beginner list - before, they stayed in place marked AVOID."""
    monkeypatch.setattr(cycle_mod.presets_mod, "beginner_check",
                        lambda facts: presets_mod.EligibilityVerdict("pass"))
    out = _ask(client, headers, "safe stocks for beginners")

    assert not {r["symbol"] for r in out["rows"]} & set(FIXTURES)
    left = _left_out(out)
    for symbol in FIXTURES:
        assert left[symbol]["checks"] == ["hard_veto"] and left[symbol]["kind"] == "failed"


def test_a_name_whose_beneish_cannot_be_computed_is_left_out_as_could_not_check(
        client, headers, monkeypatch):
    """Missing data is not a pass: with no prior-year statements the M-Score cannot be computed, and
    a beginner name is left out as 'could not check', counted apart from the failures - never read
    as a clean 0.0. (ZZAGGRES then has only one serious screen, so the two-screen veto does not
    fire: the missing Beneish is the only thing that can remove it.)"""
    _only_the_books_decide(monkeypatch)
    adapter = app_module.adapter
    original = adapter.financials

    def no_prior_year(symbol):
        statements = dict(original(symbol))
        if symbol == "ZZAGGRES":
            statements.pop("previous", None)
        return statements
    monkeypatch.setattr(adapter, "financials", no_prior_year)
    out = _ask(client, headers, "beginner stocks")

    assert "ZZAGGRES" not in {r["symbol"] for r in out["rows"]}
    entry = _left_out(out)["ZZAGGRES"]
    assert entry["kind"] == "could_not_check" and entry["checks"] == ["beneish"]
    assert "could not check Beneish" in entry["reason"]
    assert out["left_out_for_safety"]["could_not_check"] >= 1


def test_outside_the_beginner_preset_a_vetoed_name_is_still_shown_as_avoid(client, headers):
    """No change elsewhere: a plain query on the same names keeps the vetoed fixtures in their rank
    position marked AVOID (gates label, they do not remove), and has no safety section."""
    out = _ask(client, headers, "top stocks")

    rows = {r["symbol"]: r for r in out["rows"]}
    for symbol in FIXTURES:
        assert rows[symbol]["action"] == "AVOID", rows.get(symbol)
    assert out["left_out_for_safety"] is None
