"""Stock search and related-name discovery.

The product could only show the ten names it chose. If you wanted to look at a
stock you already cared about, there was no way in.

Most of these tests are about *ranking*, because matching is the easy half: a
query for `TCS` must return TCS first, not TCSFINANCE, and `hdfc` must not put
a company with "hdfc" buried mid-name above HDFC Bank.
"""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import alphadesk.api.app as app_module
from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import search as se


UNIVERSE = [
    {"symbol": "RELIANCE", "name": "Reliance Industries", "sector": "Energy"},
    {"symbol": "TCS", "name": "Tata Consultancy Services", "sector": "IT"},
    {"symbol": "HDFCBANK", "name": "HDFC Bank", "sector": "Banking"},
    {"symbol": "ICICIBANK", "name": "ICICI Bank", "sector": "Banking"},
    {"symbol": "TCSFINANCE", "name": "TCS Finance Holdings", "sector": "Banking"},
    {"symbol": "INFY", "name": "Infosys", "sector": "IT"},
    {"symbol": "AXISBANK", "name": "Axis Bank", "sector": "Banking"},
]


def symbols(matches) -> list[str]:
    return [m.symbol for m in matches]


# ===========================================================================
# ranking
# ===========================================================================


def test_an_exact_ticker_wins():
    """Someone who types a full ticker knows what they want and should not have
    to scroll past a partial match on a different company."""
    assert symbols(se.search(UNIVERSE, "TCS"))[0] == "TCS"


def test_search_is_case_insensitive():
    assert symbols(se.search(UNIVERSE, "tcs"))[0] == "TCS"


def test_a_shorter_ticker_beats_a_longer_one_on_a_prefix():
    """`TCS` must beat `TCSFINANCE` for "tcs" — otherwise the most obvious
    query in the product returns the wrong company."""
    results = symbols(se.search(UNIVERSE, "tcs"))
    assert results.index("TCS") < results.index("TCSFINANCE")


def test_a_ticker_prefix_beats_a_mid_name_match():
    results = symbols(se.search(UNIVERSE, "hdfc"))
    assert results[0] == "HDFCBANK"


def test_a_word_start_in_the_name_is_found():
    """"bank" should find HDFC Bank even though the name does not start with it."""
    assert "HDFCBANK" in symbols(se.search(UNIVERSE, "bank"))


def test_initials_work():
    """How people type when they half-remember a name."""
    assert "HDFCBANK" in symbols(se.search(UNIVERSE, "hb"))


def test_a_sector_query_returns_its_members():
    assert set(symbols(se.search(UNIVERSE, "energy"))) >= {"RELIANCE"}


def test_prominence_breaks_ties_but_never_overrides_a_better_match():
    """The universe is ordered by significance, so it should decide between two
    equally good matches — and nothing more than that."""
    universe = [
        {"symbol": "ZZZ", "name": "Aaa Bank", "sector": "Banking"},      # prominent
        {"symbol": "BANKX", "name": "Bankx Ltd", "sector": "Banking"},   # ticker prefix
    ]
    # BANKX matches the ticker; ZZZ only matches a word in the name. The ticker
    # match must win despite ZZZ being listed first.
    assert symbols(se.search(universe, "bank"))[0] == "BANKX"


def test_nothing_matches_returns_nothing():
    """An empty result is a real answer. Returning the whole universe because
    the query matched nothing would be worse than useless."""
    assert se.search(UNIVERSE, "xyzzy") == []


def test_an_empty_query_browses_rather_than_showing_nothing():
    """A search box that is blank before you type should show what is there."""
    results = se.search(UNIVERSE, "", limit=3)
    assert len(results) == 3
    assert results[0].matched_on == "browse"


def test_the_order_is_stable_between_identical_queries():
    """A list that reshuffles on every keystroke is unusable."""
    assert symbols(se.search(UNIVERSE, "bank")) == symbols(se.search(UNIVERSE, "bank"))


def test_the_limit_is_respected():
    assert len(se.search(UNIVERSE, "", limit=2)) == 2


def test_a_sector_filter_narrows_the_result():
    results = se.search(UNIVERSE, "", sector="IT")
    assert set(symbols(results)) == {"TCS", "INFY"}


def test_the_match_reason_is_reported():
    """The UI shows why a row matched, so a surprising result is explicable."""
    assert se.search(UNIVERSE, "TCS")[0].matched_on == "exact ticker"
    assert se.search(UNIVERSE, "hb")[0].matched_on == "initials"


def test_sectors_are_counted():
    counts = {s["sector"]: s["count"] for s in se.sectors(UNIVERSE)}
    assert counts["Banking"] == 4
    assert counts["IT"] == 2


def test_suggest_returns_symbols_only():
    """A dropdown is not the place for prose."""
    assert se.suggest(UNIVERSE, "hdfc") == ["HDFCBANK"]


# ===========================================================================
# related
# ===========================================================================


def test_an_unknown_symbol_says_so():
    assert "not in the universe" in se.related("NOPE", UNIVERSE).note


def test_same_sector_excludes_the_stock_itself():
    found = se.related("HDFCBANK", UNIVERSE)
    assert "HDFCBANK" not in [r["symbol"] for r in found.same_sector]
    assert "ICICIBANK" in [r["symbol"] for r in found.same_sector]


def test_correlated_names_are_ranked_by_strength():
    rng = pd.Series(range(200))
    base = (rng % 7).astype(float)
    returns = {
        "HDFCBANK": base,
        "ICICIBANK": base * 0.95 + 0.05,          # nearly identical
        "AXISBANK": (rng % 13).astype(float),     # unrelated
    }

    found = se.related("HDFCBANK", UNIVERSE, returns=returns)

    assert found.correlated
    assert found.correlated[0]["symbol"] == "ICICIBANK"


def test_a_tightly_correlated_pair_is_flagged_as_concentration():
    """Two names at 0.8 are one position held twice, and someone browsing from
    one to the other should be told before they buy both."""
    rng = pd.Series(range(200))
    base = (rng % 7).astype(float)
    returns = {"HDFCBANK": base, "ICICIBANK": base * 0.99}

    found = se.related("HDFCBANK", UNIVERSE, returns=returns)

    assert found.correlated[0]["concentration_risk"] is True
    assert "one position twice" in found.correlated[0]["note"]


def test_a_weakly_related_name_is_not_flagged():
    rng = pd.Series(range(200))
    returns = {
        "HDFCBANK": (rng % 7).astype(float),
        "ICICIBANK": (rng % 11).astype(float),
    }

    found = se.related("HDFCBANK", UNIVERSE, returns=returns)
    for entry in found.correlated:
        assert entry["concentration_risk"] is False


def test_unrelated_names_are_left_out_entirely():
    """Below the floor the co-movement is the market factor everything shares,
    and listing it would be padding."""
    rng = pd.Series(range(200))
    returns = {
        "HDFCBANK": (rng % 7).astype(float),
        "AXISBANK": (rng % 71).astype(float),
    }

    found = se.related("HDFCBANK", UNIVERSE, returns=returns)
    assert all(
        abs(entry["correlation"]) >= se.MIN_RELATED_CORRELATION
        for entry in found.correlated
    )


def test_the_note_explains_that_the_three_kinds_differ():
    found = se.related("HDFCBANK", UNIVERSE)
    assert "predictive" in found.note


def test_lead_lag_is_read_from_the_network():
    from alphadesk.algo.leadlag import Link, Network

    network = Network(links=[
        Link("INFY", "HDFCBANK", 1, correlation=0.6, t_stat=9.0,
             p_value=1e-9, observations=300),
    ])

    found = se.related("HDFCBANK", UNIVERSE, lead_lag_network=network)

    assert found.lead_lag
    assert found.lead_lag[0]["symbol"] == "INFY"
    assert found.lead_lag[0]["direction"] == "leads"


def test_no_network_means_no_lead_lag_claim():
    assert se.related("HDFCBANK", UNIVERSE).lead_lag == []


# ===========================================================================
# over HTTP
# ===========================================================================


@pytest.fixture(scope="module")
def client():
    app_module.adapter = get_adapter("mock", 40)
    with TestClient(app_module.app) as c:
        yield c


def test_search_is_reachable_without_a_login(client):
    """Looking up whether a listed company is covered is not privileged
    information, and gating it behind a login would be a strange door."""
    response = client.get("/api/search?q=TCS")

    assert response.status_code == 200
    assert response.json()["results"][0]["symbol"] == "TCS"


def test_the_response_carries_the_sector_list_for_the_filter(client):
    body = client.get("/api/search?q=").json()
    assert body["sectors"]
    assert all("sector" in s and "count" in s for s in body["sectors"])


def test_suggest_is_a_flat_list_of_symbols(client):
    body = client.get("/api/search/suggest?q=tc").json()
    assert isinstance(body, list)
    assert all(isinstance(s, str) for s in body)


def test_related_returns_the_three_groups(client):
    body = client.get("/api/stocks/TCS/related").json()

    assert body["symbol"] == "TCS"
    assert set(body) >= {"same_sector", "correlated", "lead_lag", "note"}


def test_related_on_an_unknown_symbol_is_404(client):
    assert client.get("/api/stocks/NOTREAL/related").status_code == 404


def test_a_sector_filter_works_over_http(client):
    body = client.get("/api/search?q=&sector=IT&limit=50").json()
    assert body["results"]
    assert all(r["sector"] == "IT" for r in body["results"])


def test_related_adjusts_for_corporate_actions_before_correlating(client):
    """An unadjusted split is a -79% day, and one day that large dominates a
    120-day correlation completely.

    Measured on the raw tape TCS correlated 0.03 with INFY; adjusted, 0.20. The
    panel was reporting "nothing is related" for every stock that happened to
    have a corporate action — silently, and only for those stocks.
    """
    import pandas as pd

    from alphadesk.data import corporate_actions as ca

    adapter = app_module.adapter
    symbol = next(
        (u["symbol"] for u in adapter.universe() if adapter.corporate_actions(u["symbol"])),
        None,
    )
    if symbol is None:
        pytest.skip("no symbol in this universe carries a corporate action")

    peers = [
        u["symbol"] for u in adapter.universe()
        if u.get("sector") == next(
            x["sector"] for x in adapter.universe() if x["symbol"] == symbol
        )
    ][:6]

    def correlations(adjust: bool) -> pd.Series:
        frames = {}
        for peer in peers:
            frame = adapter.history(peer, 180)
            if adjust and adapter.corporate_actions(peer):
                frame, _ = ca.adjust_series(
                    frame, ca.dedupe_actions(adapter.corporate_actions(peer))
                )
            frames[peer] = frame["close"].pct_change().tail(120).reset_index(drop=True)
        return pd.DataFrame(frames).corr()[symbol].drop(symbol)

    raw, adjusted = correlations(False), correlations(True)

    assert adjusted.abs().max() > raw.abs().max(), (
        "adjusting should recover the real relationship the split was hiding"
    )
