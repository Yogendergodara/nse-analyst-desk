"""Reading a query into filters, resolving them on the real universe, and the closest
matches when nothing fits (P-9 stage 1 and 2).

The LLM only ever turns words into filters drawn from a fixed vocabulary; it cannot name
a ticker or invent a sector, and if it is down the keyword parser answers. The resolver
is plain filtering over the real universe. All of it is tested without a model.

NOT verified against a real model: how well a real LLM reads real queries.
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.services.query_reader import (
    QueryReading, SizeBands, closest_matches, read_query, resolve_reading,
)

UNIVERSE = (
    [{"symbol": f"CHM{i}", "name": f"Chem {i}", "sector": "Chemicals"} for i in range(8)]
    + [{"symbol": f"PHR{i}", "name": f"Pharma {i}", "sector": "Pharma"} for i in range(6)]
    + [{"symbol": "TCS", "name": "Tata Consultancy", "sector": "IT"}]
)


def q(value, quote):
    """A reply entry the way the reader now asks for it: the value and the query words it came from."""
    return {"value": value, "quote": quote}


class _LLM:
    def __init__(self, reply=None, enabled=True, error=None):
        self.reply, self.enabled, self.error = reply, enabled, error

    async def complete_json(self, **kw):
        if self.error:
            raise self.error
        return self.reply, 3


def _read(text, llm=None, tags=None):
    return asyncio.run(read_query(text, UNIVERSE, llm_factory=(lambda: llm) if llm else None,
                                  tag_vocabulary=tags or []))


# ---------------------------------------------------------------- reading


def test_a_valid_llm_reading_becomes_filters_and_is_echoed():
    r = _read("top 10 chemical mid-tier", _LLM({"sectors": [q("Chemicals", "chemical")], "size": q("mid", "mid-tier")}))
    assert r.filters.sectors == ["Chemicals"] and r.filters.size == "mid"
    assert r.source == "llm" and r.read_as == "Chemicals · Mid cap"


def test_the_llm_cannot_introduce_a_ticker_or_an_invented_sector():
    """The headline rule: a filter drawn from a fixed vocabulary cannot be a symbol."""
    r = _read("chemical", _LLM({"sectors": [q("Chemicals", "chemical"), q("TCS", "chemical"), q("Rocket Fuel", "chemical")],
                                "symbols": ["RELIANCE"], "industries": [q("FAKE", "chemical")]}))
    assert r.filters.sectors == ["Chemicals"]
    joined = " ".join(r.ignored)
    assert "TCS" in joined and "Rocket Fuel" in joined and "RELIANCE" in joined


def test_a_reading_with_nothing_valid_falls_back_to_the_keyword_parser():
    r = _read("chemical", _LLM({"sectors": [q("TCS", "chemical")]}))
    assert r.source == "keywords" and r.filters.sectors == ["Chemicals"]


def test_with_the_llm_down_the_keyword_parser_answers():
    for llm in (None, _LLM(enabled=False), _LLM(error=RuntimeError("down"))):
        r = _read("chemical companies", llm)
        assert r.source == "keywords" and r.filters.sectors == ["Chemicals"]


def test_a_failing_llm_is_noted_not_hidden():
    """Noted in its own field (`reader`), not buried among the ignored words."""
    r = _read("chemical", _LLM(error=RuntimeError("down")))
    assert r.reader["model"] == "failed" and r.reader["notice"]


def test_numeric_constraints_always_come_from_the_deterministic_parser():
    r = _read("chemical with low debt", _LLM({"sectors": [q("Chemicals", "chemical")]}))
    assert [c.field for c in r.intent.constraints] == ["debt_equity"]


def test_size_words_become_a_size_filter_not_a_market_cap_constraint():
    """themes.py maps 'mid cap' to `market_cap <=`, which reads as 'at most', so a mid-cap
    query included small caps. The reader takes size words out before that parser sees
    them."""
    r = _read("top 10 mid cap chemical")
    assert r.filters.size == "mid" and r.filters.sectors == ["Chemicals"]
    assert not [c for c in r.intent.constraints if c.field == "market_cap"]
    assert "tier" not in r.intent.unmatched and "mid" not in r.intent.unmatched


@pytest.mark.parametrize("phrase,band", [
    ("large cap", "large"), ("largecap", "large"), ("big companies", "large"),
    ("mid cap", "mid"), ("midcap", "mid"), ("mid-tier", "mid"), ("mid tier", "mid"),
    ("small cap", "small"), ("smallcap", "small"), ("small companies", "small"),
])
def test_size_phrases(phrase, band):
    assert _read(f"{phrase} chemical").filters.size == band


def test_the_signature_is_stable_and_distinguishes_questions():
    a, b = _read("chemical mid cap"), _read("chemical mid cap")
    assert a.signature == b.signature
    assert a.signature != _read("chemical large cap").signature
    assert a.signature != _read("pharma mid cap").signature


def test_the_reading_prompt_is_versioned():
    from alphadesk.agents import contracts
    import alphadesk.services.query_reader  # noqa: F401

    assert contracts.PROMPTS.active("query_reader") is not None


# --------------------------------------------------------------- resolving


class _Bands(SizeBands):
    available = True

    def __init__(self, mapping):
        self.mapping = mapping

    def band_of(self, symbol):
        return self.mapping.get(symbol)


def _resolve(reading, size_of=None, tags=None, fundamentals=None):
    return asyncio.run(resolve_reading(reading, UNIVERSE, fundamentals or {},
                                       size_of=size_of or SizeBands(), tags=tags or {}))


def test_a_sector_filter_returns_exactly_that_sectors_names():
    e = _resolve(_read("chemical"))
    assert sorted(e.symbols) == sorted(u["symbol"] for u in UNIVERSE if u["sector"] == "Chemicals")


def test_no_name_outside_the_filters_ever_appears():
    e = _resolve(_read("pharma"))
    assert all(s.startswith("PHR") for s in e.symbols)


def test_an_industry_tag_can_select_names_the_sector_label_missed():
    tags = {"TCS": ["specialty chemicals"]}
    r = QueryReading.from_filters("specialty chemicals", industries=["specialty chemicals"])
    assert _resolve(r, tags=tags).symbols == ["TCS"]


def test_a_size_filter_keeps_only_that_band_and_counts_the_unclassified():
    bands = _Bands({"CHM0": "mid", "CHM1": "mid", "CHM2": "large", "CHM3": "small"})
    e = _resolve(_read("chemical mid cap"), size_of=bands)
    assert sorted(e.symbols) == ["CHM0", "CHM1"]
    assert e.dropped["size"] == 6


def test_a_size_query_with_no_classification_source_matches_nothing_and_says_why():
    """No AMFI ranking is available here, and inventing bands is worse than saying so."""
    e = _resolve(_read("chemical mid cap"))          # default SizeBands: unavailable
    assert e.symbols == [] and "size" in e.emptied_by
    assert "classification" in e.reason


def test_relative_constraints_reuse_the_deterministic_resolver():
    fundamentals = {f"CHM{i}": {"debt_equity": float(i)} for i in range(8)}
    e = _resolve(_read("chemical with low debt"), fundamentals=fundamentals)
    assert 0 < len(e.symbols) < 8 and "CHM0" in e.symbols and "CHM7" not in e.symbols


# ----------------------------------------------------------- closest matches


def _closest(reading, size_of=None, tags=None, fundamentals=None):
    return asyncio.run(closest_matches(reading, UNIVERSE, fundamentals or {},
                                       size_of=size_of or SizeBands(), tags=tags or {}))


def test_when_size_empties_the_list_the_closest_match_drops_size_and_says_so():
    c = _closest(_read("chemical mid cap"))
    assert c.emptied_by == "size"
    option = c.options[0]
    assert option["dropped"] == "size" and option["count"] == 8
    assert "any size" in option["label"] and len(option["symbols"]) == 8


def test_closest_matches_are_real_names_from_the_universe():
    c = _closest(_read("chemical mid cap"))
    real = {u["symbol"] for u in UNIVERSE}
    assert all(s in real for o in c.options for s in o["symbols"])


def test_a_query_that_cannot_be_relaxed_into_anything_has_no_closest_matches():
    """Unknown sector words: nothing to relax."""
    assert _closest(_read("xyzzy plugh")) is None


def test_the_closest_options_list_each_single_relaxation_that_helps():
    bands = _Bands({})                                     # nothing classified
    c = _closest(_read("chemical mid cap with low debt"), size_of=bands,
                 fundamentals={f"CHM{i}": {"debt_equity": float(i)} for i in range(8)})
    assert {o["dropped"] for o in c.options} >= {"size"}


# ------------------------------------------- readings without a sector (H3)


def test_a_size_only_llm_reading_is_accepted():
    """The reading was thrown away unless it named a sector, so a size the keyword parser could
    not see ('midsize': not in the query vocabulary) was lost."""
    r = _read("midsize firms", _LLM({"size": q("mid", "midsize")}))
    assert r.filters.size == "mid" and r.filters.sectors == [] and r.source == "llm"
    assert r.sources["size"] == "llm"


def test_a_size_from_the_model_and_a_sector_from_the_words_are_combined():
    r = _read("chemical midsize", _LLM({"size": q("mid", "midsize")}))
    assert r.filters.sectors == ["Chemicals"] and r.filters.size == "mid"
    assert r.sources == {"sectors": "keywords", "size": "llm"}


def test_an_explicit_size_phrase_in_the_query_beats_the_models_guess():
    """'mid cap' is unambiguous text; the model contradicting it is overridden and it says so."""
    r = _read("mid cap chemical", _LLM({"size": q("large", "mid cap"), "sectors": [q("Chemicals", "chemical")]}))
    assert r.filters.size == "mid" and r.sources["size"] == "keywords"
    assert any("large" in note and "overridden" in note for note in r.ignored)


def test_a_horizon_only_reading_is_accepted_and_selects_nothing():
    """It is a true reading of what was asked, and honestly nothing to filter on."""
    r = _read("stocks to hold", _LLM({"horizon": q("positional", "hold")}))
    assert r.filters.horizon == "positional" and r.source == "llm"
    assert _resolve_plain(r).symbols == [] and _resolve_plain(r).emptied_by == "query"


def test_an_empty_or_invalid_model_reading_still_falls_back_to_the_words():
    for reply in ({}, {"sectors": [q("TCS", "chemical")]}, {"size": q("huge", "chemical")},
              {"horizon": q("someday", "chemical")}):
        r = _read("chemical", _LLM(reply))
        assert r.source == "keywords" and r.filters.sectors == ["Chemicals"], reply


def test_an_invalid_size_is_reported_not_silently_dropped():
    r = _read("chemical", _LLM({"size": q("huge", "chemical"), "sectors": [q("Chemicals", "chemical")]}))
    assert any("huge" in note for note in r.ignored) and r.filters.size is None


def _resolve_plain(reading):
    return asyncio.run(resolve_reading(reading, UNIVERSE, {}, size_of=SizeBands(), tags={}))


def test_a_constraint_nobody_has_data_for_empties_the_list_instead_of_widening_it():
    """The headline failure: fundamentals are missing (a data outage), so 'lowest debt' cannot be
    applied to anyone - and the old code skipped the constraint, returning every pharma company as
    if all of them passed. An unmeasurable filter must say so and return nothing."""
    import asyncio

    from alphadesk.adapters.mock_nse import get_adapter
    from alphadesk.services import query_reader as qr

    universe = get_adapter("mock", 502).universe()
    reading = asyncio.run(qr.read_query("low debt pharma", universe, llm_factory=None,
                                        tag_vocabulary=[]))
    eligible = asyncio.run(qr.resolve_reading(reading, universe, {}, None, {}))

    assert eligible.symbols == []
    assert eligible.emptied_by == "lowest debt equity"
    assert "has a measured value" in eligible.reason


def test_a_horizon_stated_in_the_words_beats_the_models_guess_and_says_so():
    r = _read("stocks for the long term", _LLM({"horizon": q("positional", "long term")}))
    assert r.filters.horizon == "long" and r.sources["horizon"] == "keywords"
    assert any("positional" in note and "overridden" in note for note in r.ignored)


# ------------------------------------------- is the AI reading on? (shown on the page)


def test_the_reading_says_plainly_when_the_model_failed_and_keywords_were_used():
    """The headline failure: a 401 from the provider appeared only as a line inside 'Ignored', so a
    user could not tell the query had been read by keywords. It is now a field of its own."""
    r = _read("chemical", _LLM(error=RuntimeError("401 Unauthorized")))
    assert r.reader == {"model": "failed", "notice": "AI reading unavailable, read by keywords",
                        "detail": "RuntimeError"}
    assert not any("401" in note for note in r.ignored), "the provider's error is not a user's word"
    assert r.to_dict()["reader"] == r.reader and r.filters.sectors == ["Chemicals"]


def test_a_model_that_is_switched_off_is_reported_as_off():
    assert _read("chemical").reader["model"] == "off"
    assert _read("chemical", _LLM(enabled=False)).reader == {
        "model": "off", "notice": "AI reading unavailable, read by keywords", "detail": "no model configured"}


def test_a_model_that_answered_is_reported_as_used_even_when_it_found_nothing():
    assert _read("chemical", _LLM({"sectors": [q("Chemicals", "chemical")]})).reader == {
        "model": "used", "notice": None, "detail": None}
    assert _read("gold", _LLM({})).reader["model"] == "used"


def test_a_reply_that_is_not_a_reading_counts_as_a_failure():
    assert _read("chemical", _LLM("sorry, I cannot help")).reader["model"] == "failed"


# ------------------------------------------- every concept must quote the words it came from


def test_a_concept_the_model_added_without_words_to_quote_is_dropped_and_reported():
    """The headline failure: asked about 'startups', a real model also returned a small-cap size and
    a growth tilt - concepts that 'go with' startups but that the user never said. Each now has to
    quote the query words it came from; the preset's own words are there, the size's are not."""
    reply = {"preset": q("preset.startup", "startups"),
             "size": q("small", "small cap"), "tilts": [q("tilt.growth", "growth")]}
    r = _read("top 10 startups to invest", _LLM(reply))
    assert r.filters.size is None and r.filters.tilts == []
    assert r.filters.preset == "preset.startup"      # its words ("startups") are in the query
    notes = " ".join(r.ignored)
    assert "size 'small' dropped" in notes and "'small cap' is not in the query" in notes
    assert "tilt 'tilt.growth' dropped" in notes


def test_a_value_with_no_quote_at_all_is_dropped_and_the_words_answer():
    """A plain value (the old reply shape) has nothing to check, so it is not trusted."""
    r = _read("chemical", _LLM({"sectors": ["Chemicals"], "size": "mid"}))
    assert r.source == "keywords" and r.filters.size is None
    assert r.filters.sectors == ["Chemicals"] and r.sources["sectors"] == "keywords"
    assert sum("gave no words of the query" in n for n in r.ignored) == 2


def test_a_quote_must_be_whole_words_not_a_fragment_of_a_longer_word():
    """'cap' is inside 'capital goods'; quoting it must not justify a cap-size filter."""
    r = _read("capital goods", _LLM({"size": q("small", "cap")}))
    assert r.filters.size is None
    assert any("'cap' is not in the query" in n for n in r.ignored)


def test_a_quote_is_matched_ignoring_case_and_spacing():
    r = _read("Top  10  MID   cap pharma", _LLM({"size": q("mid", "mid cap")}))
    assert r.filters.size == "mid" and not any("dropped" in n for n in r.ignored)
