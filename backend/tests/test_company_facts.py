"""Facts a company's disclosure states: founding year, ownership, and what they unlock (P-10, H14).

What can break and would matter: a founding year or an ownership claim that is NOT in the company's
own text (a model's invention attached to a real company); a company whose disclosure says nothing
treated as "not a PSU" or as a startup; an old business shown as a startup; a PSU/MNC query that
answers with the whole universe when no facts were ever read.
"""

from __future__ import annotations

import asyncio
from datetime import date

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import new_listing as NL
from alphadesk.data import company_facts as CF
from alphadesk.data import psu_list as PL
from alphadesk.services import query_reader as qr

TODAY = date(2026, 9, 30)
UNIVERSE = get_adapter("mock", 502).universe()
SYMS = [u["symbol"] for u in UNIVERSE]


# ------------------------------------------------------------- founding year (read by code)


def test_the_founding_year_is_the_one_in_the_closing_sentence_and_that_sentence_is_the_quote():
    text = ("Mazagon Dock Limited changed its name to Mazagon Dock Shipbuilders Limited in May 2015. "
            "Mazagon Dock Shipbuilders Limited was founded in 1934 and is based in Mumbai, India.")
    year, quote = CF.founded_year(text)
    assert year == 1934 and quote.startswith("Mazagon Dock Shipbuilders") and quote in text


@pytest.mark.parametrize("text", [
    "The company builds ships. Its subsidiary raised funds in 2019.",    # a year, not a founding
    "Acme was founded in 2087 and is based in Pune.",                    # in the future
    "Acme was founded in 1234 and is based in Pune.",                    # a parse error
    "", None,
])
def test_a_text_that_does_not_state_a_plausible_founding_year_gives_none(text):
    assert CF.founded_year(text, today=TODAY) is None


# ------------------------------------------------------------------- ownership (a model reads it,
# code checks the quote)

MARUTI = ("Maruti Suzuki India Limited manufactures cars. The company was incorporated in 1981 and "
          "is headquartered in New Delhi, India. Maruti Suzuki India Limited operates as a subsidiary "
          "of Suzuki Motor Corporation.")
SERVES_GOVT = "The company provides software to banks, insurers and the public sector in India."


def test_a_description_that_only_mentions_government_clients_is_never_asked_about_ownership():
    """The headline failure: 'serves the public sector' read as 'is a PSU'. With no evidence phrase
    the model is not even called, so it cannot be talked into a claim."""
    assert not CF.has_ownership_evidence(SERVES_GOVT)
    assert CF.has_ownership_evidence(MARUTI)


def test_an_ownership_claim_is_kept_only_when_its_quote_is_in_the_text_and_proves_it():
    good = {"ownership": "mnc", "parent": "Suzuki Motor Corporation", "parent_country": "Japan",
            "quote": "Maruti Suzuki India Limited operates as a subsidiary of Suzuki Motor Corporation."}
    assert CF.validate_ownership(good, MARUTI)[0]["ownership"] == "mnc"

    rejected = {
        "invented quote": {**good, "quote": "Maruti is wholly owned by Suzuki Motor Corporation of Japan."},
        "no evidence phrase": {**good, "quote": "Maruti Suzuki India Limited manufactures cars."},
        "psu from a mnc quote": {**good, "ownership": "psu"},
        "parent not in the quote": {**good, "parent": "Toyota Motor Corporation"},
        "no parent named": {**good, "parent": None},
        "no parent country": {**good, "parent_country": None},
        "an Indian parent": {**good, "parent_country": "India"},
        "unknown class": {**good, "ownership": "private"},
    }
    for label, reply in rejected.items():
        assert CF.validate_ownership(reply, MARUTI)[0] is None, label
    assert CF.validate_ownership({"ownership": None, "quote": ""}, MARUTI)[0] is None


def test_a_company_the_model_could_not_read_is_left_out_so_a_rerun_asks_again():
    """A failed call is not 'nothing stated': saving it as a fact-less row would hide the company
    from every later run."""
    class Adapter:
        def business_summary(self, symbol):
            return MARUTI

    class Down:
        enabled = True

        async def complete_json(self, **_):
            raise RuntimeError("429")

    index = CF.CompanyFactsIndex()
    counts = asyncio.run(CF.facts_universe(Adapter(), CF.OwnershipReader(lambda: Down()), index, ["MARUTI"]))
    assert counts["ownership_failed"] == 1 and index.get("MARUTI") is None


def test_the_founding_year_is_saved_even_when_no_model_is_asked():
    class Adapter:
        def business_summary(self, symbol):
            return SERVES_GOVT + " Acme was founded in 2005 and is based in Pune."

    index = CF.CompanyFactsIndex()
    counts = asyncio.run(CF.facts_universe(Adapter(), CF.OwnershipReader(lambda: None), index, ["ACME"]))
    facts = index.get("ACME")
    assert facts.founded_year == 2005 and facts.ownership is None and counts["ownership_asked"] == 0


# ---------------------------------------------------------------- PSU / MNC as a query filter


def _funds(owners=None, years=None, dates=None, psu=None):
    """Fundamentals rows; a symbol in `owners` has had its facts read (value may be None = not stated).
    Ownership goes through the same merge the app runs; `psu` is DIPAM's list (None = unavailable)."""
    out = {u["symbol"]: {} for u in UNIVERSE}
    for s in out:
        facts = CF.CompanyFacts(s, ownership=owners[s]) if s in (owners or {}) else None
        out[s].update(PL.merge_ownership(s, facts, psu))
    for s, v in (years or {}).items():
        out[s]["founded_year"] = v
    for s, v in (dates or {}).items():
        out[s]["listing_date"] = v
    return out


def _read(text):
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))


def _resolve(text, funds):
    return asyncio.run(qr.resolve_reading(_read(text), UNIVERSE, funds, None, {}, today=TODAY))


@pytest.mark.parametrize("words,cls", [("psu stocks", "psu"), ("PSUs", "psu"),
                                       ("public sector companies", "psu"), ("mnc stocks", "mnc"),
                                       ("multinational companies", "mnc")])
def test_ownership_words_are_read_as_the_filter_and_consumed(words, cls):
    r = _read(words)
    assert r.filters.ownership == cls
    notes = " ".join(r.ignored).lower()
    assert not any(w in notes for w in ("psu", "mnc", "public", "multinational")), notes


def test_an_mnc_query_lists_only_names_whose_disclosure_says_so_and_counts_those_that_do_not_say():
    """The headline failure: a company whose disclosure is silent shown as an MNC, or counted as a
    domestic company. Silent is 'not stated': left out of the list and reported. (PSU rests on
    DIPAM's list as well: test_psu_list.py.)"""
    a, b, c, d = SYMS[:4]
    out = _resolve("mnc stocks", _funds(owners={a: "mnc", b: "psu", c: None, d: "mnc"}))
    assert set(out.symbols) == {a, d}
    assert out.dropped["ownership not stated"] == 1
    assert out.steps[-1]["step"] == "filter.ownership"


def test_with_no_ownership_facts_read_the_answer_is_empty_and_says_why_not_the_universe():
    out = _resolve("mnc stocks", _funds())
    assert out.symbols == [] and out.emptied_by == "ownership" and "tag-company-facts" in out.reason


def test_when_no_disclosure_names_an_mnc_the_answer_is_empty_and_the_reason_says_how_many_were_silent():
    out = _resolve("mnc stocks", _funds(owners={s: None for s in SYMS[:5]}))
    assert out.symbols == [] and out.emptied_by == "ownership" and "5 of 5" in out.reason


def test_ownership_combines_with_a_sector_and_the_user_can_drop_it():
    banks = [u["symbol"] for u in UNIVERSE if u["sector"] == "Banking"][:2]
    owners = {s: ("psu" if s == banks[0] else None) for s in banks}
    dipam = PL.PsuList(by_symbol={}, source="DIPAM", retrieved_on=TODAY, page_last_updated=None,
                       unmatched=0)
    out = _resolve("psu banks", _funds(owners=owners, psu=dipam))
    assert out.symbols == [banks[0]]
    r = qr.apply_correction(_read("psu banks"), drop=("ownership",))
    assert r.filters.ownership is None and r.filters.sectors == ["Banking"]


# --------------------------------------------------------------- startup = young at listing


def test_the_age_boundary_is_inclusive_and_an_unknown_fact_is_neither_young_nor_old():
    listed = date(2024, 6, 1)
    assert NL.young_at_listing(2004, listed) is True        # 20 years: passes
    assert NL.young_at_listing(2003, listed) is False       # 21 years: excluded
    assert NL.young_at_listing(None, listed) is None
    assert NL.young_at_listing(2004, None) is None
    assert NL.young_at_listing(2025, listed) is None        # founded after it listed: a data error


def _startup(years, extra_dates=None):
    syms = SYMS[:6]
    dates = {s: date(2024, 3, 1) for s in syms}
    dates.update(extra_dates or {})
    return syms, _resolve("top 10 startups", _funds(years=years, dates=dates))


def test_an_old_business_listed_recently_is_not_a_startup():
    """TMCV / HYUNDAI-style: listed last year, founded decades ago."""
    syms, out = _startup({syms_i: y for syms_i, y in zip(SYMS[:6], [2015, 1996, 2004, 2003, None, 1945])})
    assert set(out.symbols) == {SYMS[0], SYMS[2]}
    assert out.dropped["founding year not stated"] == 1, "unknown is counted, never passed"
    assert out.dropped["older than 20 years at listing"] == 3


def test_the_label_claims_the_age_check_only_when_it_was_made():
    """Without founding years on file the 5-year rule stands alone and the label must not promise
    young companies; once every name was checked, it says so and still says what is not checked."""
    unchecked = _read("top 10 startups")
    resolved = asyncio.run(qr.resolve_reading(
        unchecked, UNIVERSE, _funds(dates={s: date(2024, 3, 1) for s in SYMS[:3]}), None, {}, today=TODAY))
    assert resolved.symbols and not unchecked.age_rule_applied and "demergers" in unchecked.read_as

    checked = _read("top 10 startups")
    asyncio.run(qr.resolve_reading(
        checked, UNIVERSE, _funds(years={SYMS[0]: 2015}, dates={SYMS[0]: date(2024, 3, 1)}), None, {},
        today=TODAY))
    assert checked.age_rule_applied
    assert "within 20 years" in checked.read_as and "route not checked" in checked.read_as
    assert "demergers" not in checked.read_as


def test_a_parent_that_is_itself_a_covered_company_is_indian_whatever_the_model_says():
    """The first real run read HINDPETRO ('a subsidiary of Oil and Natural Gas Corporation Limited') as
    an MNC: the model took an Indian PSU for a foreign parent. A parent that is one of the companies
    in the covered universe cannot be foreign, so the claim is rejected without asking the model again."""
    text = "Hindustan Petroleum refines oil. It operates as a subsidiary of Oil and Natural Gas Corporation Limited."
    reply = {"ownership": "mnc", "parent": "Oil and Natural Gas Corporation Limited",
             "parent_country": "Singapore",
             "quote": "It operates as a subsidiary of Oil and Natural Gas Corporation Limited."}
    assert CF.validate_ownership(reply, text)[0] is not None          # nothing else to object to
    why = CF.validate_ownership(reply, text, covered_names=["Oil & Natural Gas Corp", "HDFC Bank"])[1]
    assert "itself a covered Indian company" in why
