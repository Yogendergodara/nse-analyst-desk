"""Fuzzy trigger matching (QUERY_ROUTING §14.1 N1, H21).

The keyword fallback missed 'mid tire', 'pharama', 'chemcal' and plurals like 'banks'. What can break
and would matter: a typo becoming a NAME filter (the CHOLAFIN class of failure); an ordinary word
being 'corrected' into a filter the user never asked for; a correction made silently.
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import fuzzy
from alphadesk.services import query_reader as qr

UNIVERSE = get_adapter("mock", 502).universe()


def _read(text):
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))


@pytest.mark.parametrize("a,b,d", [
    ("tier", "tier", 0), ("tire", "tier", 1), ("pharama", "pharma", 1), ("chemcal", "chemical", 1),
    ("dividand", "dividend", 1), ("banks", "bank", 1), ("ab", "ba", 1), ("abc", "xyz", 3),
])
def test_the_distance_counts_a_swap_as_one_edit(a, b, d):
    assert fuzzy.distance(a, b) == d


def test_the_distance_gives_up_early_once_it_exceeds_the_limit():
    assert fuzzy.distance("momentum", "pharma", limit=1) > 1


@pytest.mark.parametrize("text,check", [
    ("mid tire companies", lambda r: r.filters.size == "mid"),
    ("pharama companies", lambda r: r.filters.sectors == ["Pharma"]),
    ("chemcal companies", lambda r: r.filters.sectors == ["Chemicals"]),
    ("large cap banks", lambda r: r.filters.sectors == ["Banking"] and r.filters.size == "large"),
    ("techology stocks", lambda r: r.filters.sectors == ["IT"]),
])
def test_a_typo_or_a_plural_is_read_as_what_was_meant(text, check):
    assert check(_read(text)), text


def test_every_correction_is_reported_so_the_user_can_see_what_was_assumed():
    r = _read("mid tire pharama companies")
    said = {(c["from"], c["to"]) for c in r.corrections}
    assert ("tire", "tier") in said and ("pharama", "pharma") in said
    assert r.to_dict()["corrections"] == r.corrections


def test_a_typo_never_becomes_a_company_name_filter():
    """'relianse' is one edit from RELIANCE; a name is matched only by its full name or exact
    ticker, never by fuzzing (the CHOLAFIN class of failure)."""
    for text in ("relianse industries", "inforsys", "hdfcbnk", "tata chemicls"):
        r = _read(text)
        assert r.names == [], text


@pytest.mark.parametrize("word", [
    "valve", "qualify", "tender", "banker", "cheaper", "cheapest", "market", "sector", "trading",
    "business", "profit", "revenue", "turnover", "earnings", "results", "prices", "funds",
    "growing", "boldest", "poser", "cheer", "energetic", "powder", "carpet", "metallic",
])
def test_an_ordinary_word_is_not_corrected_into_a_filter(word):
    """A finance-ish word one or two letters from a trigger must be left alone: a wrong 'fix' is a
    silent filter the user never asked for."""
    r = _read(f"{word} stocks")
    assert r.corrections == [], (word, r.corrections)
    assert not r.filters.sectors and not r.filters.tilts and r.filters.size is None


def test_words_the_parser_already_knows_are_never_touched():
    r = _read("top 10 chemical companies")
    assert r.corrections == [] and r.filters.sectors == ["Chemicals"]


def test_numbers_and_tickers_are_left_alone():
    r = _read("TCS 20 PE")
    assert r.corrections == [] and r.names == ["TCS"]


def test_fuzzing_is_deterministic_and_needs_a_unique_best_match():
    assert _read("pharama companies").to_dict() == _read("pharama companies").to_dict()
    # 'metl' is one edit from both 'metal' and 'meta'-like words: no unique winner, no correction.
    assert fuzzy.correct("stoks metl", {"metal", "metals", "medal"}, set(), set())[1] == []
