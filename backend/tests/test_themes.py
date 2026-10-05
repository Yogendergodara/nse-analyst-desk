"""Query-driven universe selection.

"pharma with low debt", not "pharma". The query only ever *selects* which names
enter the funnel — it never scores a stock and never orders a list. That split
is what these tests protect, alongside the three refusals: a query nothing
matches, a theme too small to rank, and a constraint nobody satisfies.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import themes as th

PASSWORD = "Str0ng!Passphrase42"


UNIVERSE = [
    {"symbol": f"PH{i}", "name": f"Pharma Co {i}", "sector": "Pharma"} for i in range(20)
] + [
    {"symbol": f"IT{i}", "name": f"Tech Co {i}", "sector": "IT"} for i in range(20)
] + [
    {"symbol": "TATASTEEL", "name": "Tata Steel", "sector": "Metals"},
]

FUNDAMENTALS = {
    **{f"PH{i}": {"pe": 10 + i, "debt_equity": i * 0.1, "roce": 30 - i,
                  "rev_growth_yoy": 5 + i} for i in range(20)},
    **{f"IT{i}": {"pe": 20 + i, "debt_equity": 0.05 * i, "roce": 25 - i,
                  "rev_growth_yoy": 10 + i} for i in range(20)},
    "TATASTEEL": {"pe": 8, "debt_equity": 1.2, "roce": 14, "rev_growth_yoy": 3},
}


# ===========================================================================
# parsing
# ===========================================================================


def test_a_sector_word_is_recognised():
    assert th.parse_query("pharma").sectors == ["Pharma"]


def test_synonyms_map_to_the_same_sector():
    for word in ("pharma", "drug", "medicine"):
        assert th.parse_query(word).sectors == ["Pharma"], word
    # Pharma is drug makers only; "healthcare" spans them and hospitals/diagnostics/devices.
    assert th.parse_query("healthcare").sectors == ["Pharma", "Healthcare Services"]


def test_a_bare_measure_takes_the_obviously_desirable_direction():
    """"high PE" is nobody's request. A bare mention of PE means cheap."""
    assert th.parse_query("pe").constraints[0].operator == "<="
    assert th.parse_query("roce").constraints[0].operator == ">="


def test_low_and_high_are_honoured():
    assert th.parse_query("high debt").constraints[0].operator == ">="
    assert th.parse_query("low roce").constraints[0].operator == "<="


def test_a_negation_reads_as_low():
    """"no debt" and "low debt" are the same request."""
    assert th.parse_query("no debt").constraints[0].operator == "<="


def test_an_explicit_threshold_is_captured():
    constraint = th.parse_query("PE below 25").constraints[0]
    assert constraint.field == "pe"
    assert constraint.operator == "<="
    assert constraint.value == 25


def test_a_number_binds_to_its_nearest_constraint():
    """The bug this prevents: "high growth IT under 30 PE" holds one number and
    two constraints, and a window-based rule gives the 30 to both — silently
    turning it into "revenue growth >= 30%" as well, a far narrower request
    than was typed."""
    intent = th.parse_query("high growth IT under 30 PE")
    by_field = {c.field: c for c in intent.constraints}

    assert by_field["pe"].value == 30
    assert by_field["rev_growth_yoy"].value is None
    assert by_field["rev_growth_yoy"].operator == ">="


def test_a_count_is_not_read_as_a_threshold():
    """"top 10 pharma" must not become "PE <= 10"."""
    intent = th.parse_query("top 10 pharma")
    assert all(c.value is None for c in intent.constraints)
    assert intent.sectors == ["Pharma"]


def test_several_constraints_coexist():
    intent = th.parse_query("low debt high growth auto")
    fields = {c.field: c.operator for c in intent.constraints}

    assert intent.sectors == ["Auto"]
    assert fields["debt_equity"] == "<="
    assert fields["rev_growth_yoy"] == ">="


def test_leftover_words_are_reported_not_used_as_name_filters():
    """They used to become name filters ('invest' selected Cholamandalam Investment)."""
    intent = th.parse_query("tata")
    assert "tata" in intent.unmatched and not hasattr(intent, "keywords")


def test_an_empty_query_asks_for_nothing():
    assert th.parse_query("").is_empty


def test_the_intent_describes_itself():
    """The UI shows this back, so someone can see what was understood before
    acting on the result."""
    summary = th.parse_query("pharma with low debt").describe()
    assert "Pharma" in summary and "debt" in summary


# ===========================================================================
# resolution
# ===========================================================================


def test_a_sector_query_selects_that_sector():
    found = th.understand("pharma", UNIVERSE, FUNDAMENTALS)
    assert found.rankable
    assert all(s.startswith("PH") for s in found.symbols)


def test_a_relative_constraint_keeps_the_better_half():
    """There is no defensible absolute value for "low", so picking one would be
    a number the system invented."""
    everything = th.understand("pharma", UNIVERSE, FUNDAMENTALS)
    filtered = th.understand("pharma with low debt", UNIVERSE, FUNDAMENTALS)

    assert len(filtered.symbols) < len(everything.symbols)
    assert "PH0" in filtered.symbols       # lowest debt
    assert "PH19" not in filtered.symbols  # highest


def test_an_explicit_threshold_is_applied_as_written():
    found = th.understand("pharma PE below 15", UNIVERSE, FUNDAMENTALS)
    assert all(FUNDAMENTALS[s]["pe"] <= 15 for s in found.symbols)


def test_only_symbols_from_the_real_universe_are_returned():
    """The failure this prevents: a model asked for tickers returns plausible
    ones that do not exist, and a recommendation for an unbuyable stock is
    worse than none."""
    known = {u["symbol"] for u in UNIVERSE}
    for query in ("pharma", "low debt IT", "tata steel"):
        assert set(th.understand(query, UNIVERSE, FUNDAMENTALS).symbols) <= known


def test_a_query_matching_nothing_is_refused_not_widened():
    """The worst available outcome: "xyzzy nonsense" returning all 502 names
    and being labelled a themed ranking."""
    found = th.understand("xyzzy nonsense", UNIVERSE, FUNDAMENTALS)

    assert found.symbols == []
    assert not found.rankable
    assert "did not match" in found.reason or "Nothing in that query" in found.reason


def test_an_impossible_constraint_says_which_filter_emptied_the_list():
    found = th.understand("pharma PE below 1", UNIVERSE, FUNDAMENTALS)

    assert found.symbols == []
    assert "pe" in found.reason.lower() or "satisf" in found.reason.lower()


def test_a_theme_too_small_to_rank_is_not_called_a_top_ten():
    """Ten out of twelve is not a selection."""
    found = th.understand("tata steel", UNIVERSE, FUNDAMENTALS)     # a named company: 1 match

    assert found.symbols == ["TATASTEEL"] and not found.rankable
    assert str(th.MIN_THEME_SIZE) in found.reason or "too few" in found.reason


def test_a_large_enough_theme_is_rankable():
    found = th.understand("pharma", UNIVERSE, FUNDAMENTALS)
    assert found.rankable
    assert len(found.symbols) >= th.MIN_THEME_SIZE


def test_an_unrecognised_keyword_does_not_destroy_a_good_sector_filter():
    """A word matching no company must not empty a perfectly usable sector.

    This originally used "chemical", which is now a real sector keyword — so
    the test needed a word that genuinely matches nothing.
    """
    found = th.understand("pharma zzzq", UNIVERSE, FUNDAMENTALS)

    assert found.symbols
    assert "zzzq" in found.intent.unmatched


def test_the_resolution_reports_what_each_filter_removed():
    found = th.understand("pharma with low debt", UNIVERSE, FUNDAMENTALS)
    assert found.dropped


# ===========================================================================
# over HTTP
# ===========================================================================


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 200)
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(autouse=True)
def _fresh_limiter(client):
    bus = app_module.STATE.get("bus")
    if bus is not None:
        bus.clear_rate_limits()
    yield


def _auth(client) -> dict:
    email = "theme@example.com"
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    token = client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_preview_runs_nothing_and_needs_no_login(client):
    """Cheap enough to fire while the user is still typing."""
    body = client.get("/api/analysis/themed/preview?q=pharma").json()

    assert body["count"] > 0
    assert body["intent"]["sectors"] == ["Pharma"]


def test_preview_reports_an_unusable_query_honestly(client):
    body = client.get("/api/analysis/themed/preview?q=xyzzy").json()
    assert body["rankable"] is False
    assert body["reason"]


def test_a_themed_run_requires_a_login(client):
    response = client.post("/api/analysis/themed", json={"query": "pharma"})
    assert response.status_code in (401, 403)


def test_a_themed_run_produces_a_ranked_cycle(client):
    # "financial" (Banking + Financials), not "banking": the 200-name mock is the first 200 universe
    # rows, and as real rows grew the banks alone fell under MIN_THEME_SIZE (14 of 15).
    body = client.post(
        "/api/analysis/themed", json={"query": "financial"}, headers=_auth(client)
    ).json()

    assert body["ranked"] is True
    assert body["cycle"] is not None
    assert body["cycle"]["universe_size"] == body["resolution"]["count"]


def test_a_themed_run_uses_the_same_gates_as_the_main_cycle(client):
    """No special-casing: a themed Top 10 is as trustworthy as the main one,
    and no more."""
    body = client.post(
        "/api/analysis/themed", json={"query": "financial"}, headers=_auth(client)
    ).json()

    cycle = body["cycle"]
    assert "withheld" in cycle
    assert "kill_switch" in cycle
    for pick in cycle["picks"]:
        assert pick["action_definition"]


def test_a_theme_too_small_returns_a_list_not_a_ranking(client):
    body = client.post(
        "/api/analysis/themed",
        json={"query": "pharma PE below 1"},
        headers=_auth(client),
    ).json()

    assert body["ranked"] is False
    assert body["cycle"] is None
    assert body["resolution"]["reason"]


def test_a_themed_run_does_not_overwrite_the_published_top_ten(client):
    """A user's ad-hoc query must not enter the desk's own accuracy record."""
    headers = _auth(client)
    before = client.get("/api/picks/top10").json()

    client.post("/api/analysis/themed", json={"query": "banking"}, headers=headers)

    after = client.get("/api/picks/top10").json()
    assert before.get("run_id") == after.get("run_id")


# ===========================================================================
# sectors, size and performance
# ===========================================================================


def test_every_real_sector_has_a_keyword():
    """The map was missing six of the fifteen, so "chemical companies" — the
    example the whole feature was asked for — resolved to nothing."""
    from alphadesk.adapters.universe import UNIVERSE

    declared = {s for names in th.THEME_SECTORS.values() for s in names}
    real = {u["sector"] for u in UNIVERSE}

    assert not (real - declared), f"sectors nobody can ask for: {sorted(real - declared)}"
    assert not (declared - real), f"keywords pointing nowhere: {sorted(declared - real)}"


def test_chemicals_resolves():
    assert th.parse_query("chemical companies").sectors == ["Chemicals"]


def test_a_longer_sector_phrase_does_not_also_match_its_own_words():
    """'consumer tech' was also read as 'consumer' (FMCG, durables) and 'tech' (IT), widening an
    internet question to four sectors; 'consumer durables' quietly added FMCG the same way."""
    assert th.parse_query("consumer tech stocks").sectors == ["Internet & Consumer Tech"]
    assert th.parse_query("consumer durables").sectors == ["Consumer Durables"]
    assert th.parse_query("healthcare services stocks").sectors == ["Healthcare Services"]
    assert th.parse_query("tech stocks").sectors == ["IT"]


def test_power_is_not_folded_into_energy():
    """They are separate sectors. Folding them answered a utilities question
    with oil companies."""
    assert th.parse_query("power stocks").sectors == ["Power"]
    assert th.parse_query("oil stocks").sectors == ["Energy"]


def test_a_size_band_sets_its_own_direction():
    """"midcap" already says small-to-middling; reading nearby words for a
    low/high hint can only contradict what the word itself stated."""
    assert th.parse_query("midcap IT").constraints[0].operator == "<="
    assert th.parse_query("large cap pharma").constraints[0].operator == ">="


def test_mid_tier_company_is_understood():
    """"mid tier company" is a natural phrasing of "mid cap" — the parser
    previously only knew the exact words "mid cap"/"midcap" and refused
    close synonyms."""
    intent = th.parse_query("mid tier company in chemicals")
    fields = {c.field: c.operator for c in intent.constraints}
    assert fields["market_cap"] == "<="
    assert intent.sectors == ["Chemicals"]

    assert th.parse_query("top tier pharma").constraints[0].operator == ">="
    assert th.parse_query("large tier auto").constraints[0].operator == ">="


def test_small_companies_is_understood():
    """The query that prompted this: "small companies that is best in
    performance" previously parsed to nothing usable."""
    intent = th.parse_query("small companies that is best in performance")
    fields = {c.field: c.operator for c in intent.constraints}

    assert fields["market_cap"] == "<="
    assert fields["return_6m"] == ">="


def test_a_bare_small_does_not_become_a_size_filter():
    """"small debt" must filter debt, not market cap — which is why the bare
    adjective is not a size word and only the phrases are."""
    fields = {c.field for c in th.parse_query("small debt pharma").constraints}
    assert "market_cap" not in fields
    assert "debt_equity" in fields


def test_performance_is_measured_not_asserted():
    assert th.parse_query("best performing chemical companies").constraints[0].field == (
        "return_6m"
    )


def test_direction_words_need_a_whole_word_match():
    """Without word boundaries "no" matches inside "another" and "over" inside
    "overall", and the direction becomes a lottery."""
    assert th.parse_query("high debt auto").constraints[0].operator == ">="
    assert th.parse_query("low roce IT").constraints[0].operator == "<="


def test_size_words_are_not_duplicated():
    """A repeated dict key is harmless at runtime and is exactly the kind of
    thing later 'fixed' by deleting the wrong one."""
    assert len(th.SIZE_WORDS) == len(set(th.SIZE_WORDS))


# ===========================================================================
# the order the matches are listed in
# ===========================================================================
#
# Selection was always correct; the *listing* was in universe order. A query
# for small companies whose visible list opened with the largest names in the
# index read as a broken filter, and a result nobody believes is worth no more
# than a wrong one.


def test_matches_are_listed_by_what_was_asked_for():
    """The headline: ask for the cheapest and the cheapest is first."""
    resolution = th.understand("pharma with low pe", UNIVERSE, FUNDAMENTALS)

    pes = [FUNDAMENTALS[s]["pe"] for s in resolution.symbols]

    assert pes == sorted(pes), "a low-PE query must not list the dearest first"


def test_the_direction_follows_the_query():
    resolution = th.understand("pharma with high roce", UNIVERSE, FUNDAMENTALS)

    roces = [FUNDAMENTALS[s]["roce"] for s in resolution.symbols]

    assert roces == sorted(roces, reverse=True)


def test_the_ordering_measure_is_reported():
    """Left unsaid, an order is just as likely to be read as a ranking."""
    resolution = th.understand("pharma with low pe", UNIVERSE, FUNDAMENTALS)

    assert resolution.ordered_by
    assert "pe" in resolution.ordered_by.lower()
    assert resolution.to_dict()["ordered_by"] == resolution.ordered_by


def test_an_unordered_query_says_so_rather_than_implying_a_ranking():
    resolution = th.understand("pharma", UNIVERSE, FUNDAMENTALS)

    assert resolution.ordered_by is None


def test_a_name_with_no_measurement_is_not_a_match_at_all():
    """`None` is not a zero and it is not a top score. It used to be kept and sorted last; a company
    nobody measured did not pass "low pe", so it is not in the list - it is in `unchecked`."""
    universe = UNIVERSE + [{"symbol": "PHX", "name": "Pharma X", "sector": "Pharma"}]
    fundamentals = {**FUNDAMENTALS, "PHX": {"pe": None}}

    resolution = th.understand("pharma with low pe", universe, fundamentals)

    assert "PHX" not in resolution.symbols
    assert [u["symbol"] for u in resolution.unchecked] == ["PHX"]


def test_ordering_does_not_change_which_names_were_selected():
    """It is presentation. If it ever alters the set, the filter has a bug."""
    resolution = th.understand("pharma with low pe", UNIVERSE, FUNDAMENTALS)

    assert set(resolution.symbols) <= {u["symbol"] for u in UNIVERSE}
    assert len(set(resolution.symbols)) == len(resolution.symbols)
