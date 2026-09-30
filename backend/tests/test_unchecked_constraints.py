"""A numeric filter the data cannot check for a company (themes.resolve).

The headline failure: "PE under 20" kept every company whose P/E was unknown, because an unmeasured
name was waved through (`or symbol not in usable`). A company nobody measured was listed as matching
a filter nobody applied to it. Such a name belongs in a separate, labelled section - never in the
main list, and never silently dropped either.
"""

from __future__ import annotations

import asyncio

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import query_reader as qr
from alphadesk.services import themes

UNIVERSE = [{"symbol": s, "name": s, "sector": "Pharma"} for s in
            ("CHEAP", "DEAR", "UNKNOWN1", "UNKNOWN2", "MID", "LOW2")]
FUNDS = {"CHEAP": {"pe": 12.0, "debt_equity": 0.1}, "DEAR": {"pe": 45.0, "debt_equity": 2.0},
         "UNKNOWN1": {"pe": None, "debt_equity": 0.3}, "UNKNOWN2": {"debt_equity": 0.2},
         "MID": {"pe": 18.0, "debt_equity": None}, "LOW2": {"pe": 15.0, "debt_equity": 0.4}}


def test_pe_under_20_never_lists_a_company_whose_pe_is_unknown_in_the_main_list():
    res = themes.understand("pharma PE under 20", UNIVERSE, FUNDS)
    assert set(res.symbols) == {"CHEAP", "MID", "LOW2"}
    unchecked = {u["symbol"]: u for u in res.unchecked}
    assert set(unchecked) == {"UNKNOWN1", "UNKNOWN2"}
    assert unchecked["UNKNOWN1"]["reason"] == "could not check: pe unknown"
    assert res.to_dict()["unchecked"] == res.unchecked


def test_a_relative_constraint_does_not_wave_through_the_unmeasured_either():
    res = themes.understand("low debt pharma", UNIVERSE, FUNDS)
    assert "MID" not in res.symbols
    assert {u["symbol"] for u in res.unchecked} == {"MID"}
    assert res.unchecked[0]["field"] == "debt_equity"


def test_a_name_unknown_on_two_filters_is_listed_once_under_the_first_it_failed():
    funds = {**FUNDS, "UNKNOWN1": {"pe": None, "debt_equity": None}}
    res = themes.understand("pharma PE under 20 with low debt", UNIVERSE, funds)
    assert [u["symbol"] for u in res.unchecked].count("UNKNOWN1") == 1


def test_the_filtered_route_carries_the_unchecked_names_as_their_own_section():
    reading = asyncio.run(qr.read_query("pharma PE under 20", UNIVERSE, llm_factory=None,
                                        tag_vocabulary=[]))
    eligible = asyncio.run(qr.resolve_reading(reading, UNIVERSE, FUNDS, None, {}))
    assert set(eligible.symbols) == {"CHEAP", "MID", "LOW2"}
    assert {u["symbol"] for u in eligible.unchecked} == {"UNKNOWN1", "UNKNOWN2"}


def test_when_nobody_can_be_checked_the_main_list_is_empty_and_every_name_is_accounted_for():
    funds = {s: {} for s in FUNDS}
    res = themes.understand("pharma PE under 20", UNIVERSE, funds)
    assert res.symbols == [] and len(res.unchecked) == len(UNIVERSE)
    assert "measured value" in res.reason


def test_on_the_mock_every_listed_name_really_satisfies_the_number():
    adapter = get_adapter("mock", 502)
    universe = adapter.universe()
    funds = {u["symbol"]: adapter.fundamentals(u["symbol"]) for u in universe}
    for u in universe[::7]:
        funds[u["symbol"]] = {**funds[u["symbol"]], "pe": None}
    res = themes.understand("PE under 20", universe, funds)
    assert res.symbols and all(funds[s]["pe"] is not None and funds[s]["pe"] <= 20 for s in res.symbols)
    assert all(funds[u["symbol"]]["pe"] is None for u in res.unchecked)
