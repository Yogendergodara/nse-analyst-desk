"""Company-name matching: whole words, full names only, never a generic word (H2).

"top 10 startups to invest" returned CHOLAFIN, because leftover words in a query became
name filters and "invest" is a substring of "Cholamandalam Investment and Finance". A word
the parser does not understand must never be turned into a name filter: it is reported as
ignored. A company is matched only by its full name (two or more whole words) or an exact
ticker.
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.services import themes
from alphadesk.services.query_reader import SizeBands, read_query, resolve_reading

UNIVERSE = [
    {"symbol": "CHOLAFIN", "name": "Cholamandalam Investment and Finance", "sector": "Financials"},
    {"symbol": "TATACHEM", "name": "Tata Chemicals", "sector": "Chemicals"},
    {"symbol": "TATAMOTORS", "name": "Tata Motors", "sector": "Auto"},
    {"symbol": "TATAPOWER", "name": "Tata Power", "sector": "Power"},
    {"symbol": "TCS", "name": "Tata Consultancy Services", "sector": "IT"},
    {"symbol": "HDFCBANK", "name": "HDFC Bank", "sector": "Banking"},
    {"symbol": "BESTAGRO", "name": "Best Agrolife", "sector": "Chemicals"},
    {"symbol": "NEWINDIA", "name": "New India Assurance", "sector": "Financials"},
    {"symbol": "AGEINFO", "name": "Age Info Systems", "sector": "IT"},
    {"symbol": "TOPSHIPS", "name": "Top Ships India", "sector": "Infra"},
    {"symbol": "STOCKHOLD", "name": "Stock Holding Corporation", "sector": "Financials"},
    {"symbol": "COMPANYX", "name": "Companies House Ltd", "sector": "Realty"},
    {"symbol": "IT", "name": "Two Letter Ticker", "sector": "IT"},
] + [{"symbol": f"PH{i}", "name": f"Pharma {i} Labs", "sector": "Pharma"} for i in range(6)]


def _read(text):
    return asyncio.run(read_query(text, UNIVERSE, llm_factory=None))


def _resolve(reading):
    return asyncio.run(resolve_reading(reading, UNIVERSE, {}, size_of=SizeBands(), tags={}))


# ---------------------------------------------------------------- the bug


def test_top_ten_startups_to_invest_never_returns_cholafin():
    reading = _read("top 10 startups to invest")
    assert reading.names == []
    assert "CHOLAFIN" not in _resolve(reading).symbols
    assert "CHOLAFIN" not in themes.understand("top 10 startups to invest", UNIVERSE, {}).symbols


@pytest.mark.parametrize("word,symbol", [
    ("invest", "CHOLAFIN"), ("investment", "CHOLAFIN"), ("best", "BESTAGRO"),
    ("new", "NEWINDIA"), ("age", "AGEINFO"), ("top", "TOPSHIPS"),
    ("stock", "STOCKHOLD"), ("stocks", "STOCKHOLD"), ("companies", "COMPANYX"),
    ("company", "COMPANYX"),
])
def test_a_generic_word_is_never_a_name_filter(word, symbol):
    """The word is a substring or a whole word of a real company name - and still must not
    select it."""
    reading = _read(f"{word}")
    assert reading.names == [] and symbol not in _resolve(reading).symbols
    assert symbol not in themes.understand(word, UNIVERSE, {}).symbols


def test_a_word_that_is_only_part_of_a_name_does_not_match():
    for query in ("tata", "tata chem", "cholamandalam", "consultancy"):
        assert _read(query).names == [], query


# ------------------------------------------------------------ what does match


def test_a_full_company_name_matches_exactly_that_company():
    assert _read("tata chemicals").names == ["TATACHEM"]
    assert _read("show me tata motors please").names == ["TATAMOTORS"]
    assert _read("HDFC Bank").names == ["HDFCBANK"]


def test_matching_is_by_whole_words_not_substrings():
    assert _read("tata chemicalsx").names == []
    assert _read("xtata chemicals").names == []


def test_an_exact_ticker_matches():
    assert _read("what about TCS").names == ["TCS"]
    assert _read("tcs").names == ["TCS"]


def test_a_two_letter_ticker_is_not_a_name_match():
    """'IT' is a sector word far more often than a company."""
    assert _read("IT stocks").names == []


def test_a_named_company_is_found_even_when_its_name_contains_a_sector_word():
    """'Tata Chemicals' has the sector word 'chemicals' in it; the name phrase is consumed as a
    name, not also applied as a sector filter."""
    reading = _read("Tata Chemicals")
    assert reading.filters.sectors == []
    assert _resolve(reading).symbols == ["TATACHEM"]


def test_a_named_company_and_a_sector_are_both_applied():
    reading = _read("tata motors auto")
    assert _resolve(reading).symbols == ["TATAMOTORS"]
    clash = _read("tata motors pharma")
    assert _resolve(clash).symbols == [], "AND of two filters, never widened"


def test_the_reading_says_which_company_it_understood():
    assert "Tata Chemicals" in _read("tata chemicals").read_as


# --------------------------------------------------------- unknown words are reported


def test_unknown_words_are_reported_as_ignored_never_used_as_filters():
    reading = _read("pharma zzzq")
    assert any("zzzq" in note and note.startswith("Ignored") for note in reading.ignored)
    assert _resolve(reading).symbols and all(s.startswith("PH") for s in _resolve(reading).symbols)


def test_ranking_words_are_reported_as_ranking_words():
    reading = _read("best pharma")
    assert any("best" in n and "ranking word" in n for n in reading.ignored)


def test_function_words_and_numbers_are_not_reported():
    reading = _read("top 10 pharma for the year")
    joined = " ".join(reading.ignored)
    assert "the" not in joined and "10" not in joined


def test_the_parser_no_longer_produces_name_keywords():
    intent = themes.parse_query("tata zzzq pharma")
    assert not hasattr(intent, "keywords")
    assert "zzzq" in intent.unmatched and "tata" in intent.unmatched


def test_a_query_of_only_unknown_words_matches_nothing_rather_than_everything():
    reading = _read("xyzzy plugh")
    assert _resolve(reading).symbols == []
    assert themes.understand("xyzzy plugh", UNIVERSE, {}).symbols == []
