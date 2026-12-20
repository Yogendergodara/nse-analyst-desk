"""PSU = on DIPAM's list of listed CPSEs/PFIs, plus disclosures DIPAM does not cover (H14).

What can break and would matter: a government company missing from a PSU query because the model's
reading of its description was silent (the 2026-10-13 run found 1 PSU in 188); a private company
shown as a PSU (widening); a missing or expired list read as "no PSUs"; a symbol in the committed
list that is not a real universe symbol; a disagreement between sources resolved silently.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.data import psu_list as PL
from alphadesk.data.company_facts import CompanyFacts
from alphadesk.services import query_reader as qr

TODAY = date(2026, 11, 25)
UNIVERSE = get_adapter("mock", 502).universe()
SYMS = [u["symbol"] for u in UNIVERSE]


def _list(*symbols) -> PL.PsuList:
    return PL.PsuList(by_symbol={s: PL.PsuEntry(s, f"{s} LTD", "cpse", None) for s in symbols},
                      source="DIPAM", retrieved_on=date(2026, 10, 14),
                      page_last_updated=date(2026, 9, 10), unmatched=0)


def _funds(psu, owners=None):
    """Rows as app._walk_query_metrics builds them: every symbol goes through the merge."""
    out = {}
    for s in SYMS:
        facts = None
        if s in (owners or {}):
            facts = CompanyFacts(symbol=s, ownership=owners[s],
                                 ownership_quote="It is owned by the Government of India.")
        out[s] = PL.merge_ownership(s, facts, psu)
    return out


def _psu_query(funds):
    reading = asyncio.run(qr.read_query("psu stocks", UNIVERSE, llm_factory=None, tag_vocabulary=[]))
    return asyncio.run(qr.resolve_reading(reading, UNIVERSE, funds, None, {}, today=TODAY))


def test_a_symbol_on_dipams_list_is_a_psu_even_when_the_model_tag_is_null():
    """The headline failure: a listed CPSE left out of a PSU query because its description never
    says "Government of India". DIPAM's list is enough, and the row cites DIPAM with the date."""
    a, b = SYMS[:2]
    funds = _funds(_list(a), owners={a: None})          # the model read it and found nothing
    out = _psu_query(funds)
    assert a in out.symbols
    assert "DIPAM" in funds[a]["ownership_source"] and "2026-10-14" in funds[a]["ownership_source"]
    assert out.steps[-1]["on_dipam"] == 1


def test_a_company_neither_on_the_list_nor_tagged_is_not_returned():
    """No widening: a name with no source saying PSU must not appear in a PSU list."""
    a, b, c = SYMS[:3]
    out = _psu_query(_funds(_list(a), owners={b: None}))
    assert out.symbols == [a]
    assert b not in out.symbols and c not in out.symbols


def test_each_source_is_named_and_a_disagreement_is_shown_not_resolved_silently():
    """A state PSU (never on DIPAM's central list) the model read as PSU stays in, and says DIPAM
    does not list it; a DIPAM PSU the model read as an MNC stays a PSU and says the two disagree."""
    state_psu, listed = SYMS[:2]
    psu = _list(listed)
    kept = PL.merge_ownership(state_psu, CompanyFacts(state_psu, ownership="psu",
                                                      ownership_quote="owned by the Government of Gujarat"), psu)
    assert kept["ownership"] == "psu" and kept["psu_listed"] is False
    assert {c["source"] for c in kept["ownership_claims"]} == {"dipam", "model"}
    assert "not on the DIPAM" in kept["ownership_source"]
    assert kept["ownership_claims"][1]["quote"] == "owned by the Government of Gujarat"

    clash = PL.merge_ownership(listed, CompanyFacts(listed, ownership="mnc", ownership_parent="X AG",
                                                    ownership_quote="a subsidiary of X AG"), psu)
    assert clash["ownership"] == "psu" and "disagree" in clash["ownership_source"]
    assert [c["class"] for c in clash["ownership_claims"]] == ["psu", "mnc"]


def test_a_missing_unreadable_or_expired_list_means_ownership_is_unavailable_not_no_psus(tmp_path):
    """None is not 0: without the list a PSU query must say it cannot answer, not 'no PSUs' - even
    when the model happens to have tagged one PSU."""
    garbled = tmp_path / "bad.json"
    garbled.write_text("{not json", encoding="utf-8")
    expired = tmp_path / "old.json"
    raw = json.loads(PL.REFERENCE.read_text(encoding="utf-8"))
    expired.write_text(json.dumps({**raw, "retrieved_on": "2024-01-01"}), encoding="utf-8")
    for path in (tmp_path / "missing.json", garbled, expired):
        assert PL.load_psu_list(path, today=TODAY) is None, path.name

    out = _psu_query(_funds(None, owners={SYMS[0]: "psu"}))
    assert out.symbols == [] and out.emptied_by == "ownership"
    assert "not available" in out.reason and "not an answer of no PSUs" in out.reason


def test_every_symbol_in_the_committed_list_is_a_universe_symbol():
    """A DIPAM symbol that is not in the universe silently matches nothing - or worse, a typo that
    matches a different company. Only rows with a symbol count; the rest are reported, not guessed."""
    psu = PL.load_psu_list(today=date(2026, 10, 14))
    assert psu is not None
    assert set(psu.by_symbol) <= set(SYMS)
    raw = json.loads(PL.REFERENCE.read_text(encoding="utf-8"))
    assert len(psu.by_symbol) + psu.unmatched == len(raw["entries"])
