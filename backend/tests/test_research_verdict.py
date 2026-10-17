"""Research verdicts: approve / flag / reject, and the citation rule (P-9).

The LLM may reject a candidate the algorithm ranked, but only with cited evidence. A
reject with no valid citation must not remove anything: a cautious or confused model
would otherwise delete good names and backfill would replace them with worse ones.
These are the deterministic rules, tested with no model at all.

NOT verified against a real model: whether a real LLM's rejections are any good.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from alphadesk.agents.research import Document
from alphadesk.agents.research_verdict import (
    Concern, Verdict, enforce_verdict, ResearchVerdictAgent,
)

NOW = datetime(2026, 9, 29, tzinfo=timezone.utc)
DOCS = {
    "d1": Document("d1", "Q1 results", "NSE announcements", "https://x/1", NOW, "Margins fell."),
    "d2": Document("d2", "Auditor note", "BSE filings", "https://x/2", NOW, "Qualified opinion."),
}


def _raw(verdict, concerns=None, **extra):
    return {"verdict": verdict, "summary": "s", "concerns": concerns or [], **extra}


def test_a_cited_reject_stands():
    v = enforce_verdict(_raw("reject", [{"claim": "Auditor qualified the accounts", "cites": ["d2"]}]), DOCS)
    assert v.verdict == "reject" and v.downgraded_from is None
    assert v.concerns[0].cites == ["d2"]


def test_a_reject_with_no_citation_becomes_a_flag_not_a_removal():
    v = enforce_verdict(_raw("reject", [{"claim": "Looks risky", "cites": []}]), DOCS)
    assert v.verdict == "flag" and v.downgraded_from == "reject"
    assert v.uncited == ["Looks risky"], "the remark is kept, visibly unverified"


def test_a_reject_citing_a_document_that_does_not_exist_is_not_a_reject():
    """A citation the model made up is no citation."""
    v = enforce_verdict(_raw("reject", [{"claim": "Fraud", "cites": ["d99"]}]), DOCS)
    assert v.verdict == "flag" and v.concerns == []


def test_a_reject_with_no_concerns_at_all_becomes_a_flag():
    assert enforce_verdict(_raw("reject"), DOCS).verdict == "flag"


def test_an_approve_and_a_cited_flag_pass_through_unchanged():
    assert enforce_verdict(_raw("approve"), DOCS).verdict == "approve"
    flag = enforce_verdict(_raw("flag", [{"claim": "Margins fell", "cites": ["d1"]}]), DOCS)
    assert flag.verdict == "flag" and flag.concerns[0].claim == "Margins fell"


def test_a_query_mismatch_only_removes_a_name_when_it_is_cited():
    """'Is this actually a chemical company?' - the reason to reject is only as good
    as its evidence."""
    cited = enforce_verdict(
        _raw("reject", [{"claim": "Not a chemical business", "cites": ["d1"]}], matches_query=False), DOCS)
    bare = enforce_verdict(_raw("reject", [], matches_query=False), DOCS)
    assert cited.verdict == "reject" and cited.matches_query is False
    assert bare.verdict == "flag"


def test_unparseable_output_is_unavailable_never_an_approval():
    """A malformed reply is a research failure. Reading it as 'approve' would let a broken
    model wave everything through."""
    for junk in ({}, {"verdict": "maybe"}, {"verdict": 3}, None, "approve"):
        assert enforce_verdict(junk, DOCS).verdict == "unavailable"


def test_the_model_cannot_supply_a_score_or_rank():
    """Extra keys the model invents are ignored, not carried."""
    v = enforce_verdict(_raw("approve", score=99, conviction=99, rank=1, symbols=["FAKE"]), DOCS)
    assert not hasattr(v, "score") and not hasattr(v, "rank") and not hasattr(v, "symbols")


class _LLM:
    def __init__(self, reply=None, enabled=True, error=None):
        self.reply, self.enabled, self.error, self.calls = reply, enabled, error, 0

    async def complete_json(self, **kw):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply, 5


class _Provider:
    def __init__(self, docs):
        self.docs = docs

    def fetch(self, symbol, limit=12):
        return list(self.docs)


def _candidate():
    from alphadesk.services.filtered_top import Candidate

    return Candidate(symbol="AARTIIND", name="Aarti", sector="Chemicals", algo_rank=1,
                     probability=0.7, action="ACCUMULATE", conviction=61.0, reason="ok")


def _judge(llm, docs=None):
    agent = ResearchVerdictAgent(_Provider(list(DOCS.values()) if docs is None else docs),
                                 llm_factory=lambda: llm)
    return asyncio.run(agent.judge(_candidate(), "Chemicals · Mid cap"))


def test_the_agent_passes_a_valid_model_reply_through_the_validator():
    v = _judge(_LLM(_raw("reject", [{"claim": "Qualified opinion", "cites": ["d2"]}])))
    assert v.verdict == "reject" and v.model


def test_no_source_material_means_unavailable_and_no_model_call():
    llm = _LLM(_raw("approve"))
    v = _judge(llm, docs=[])
    assert v.verdict == "unavailable" and llm.calls == 0


def test_a_disabled_model_means_unavailable():
    assert _judge(_LLM(_raw("approve"), enabled=False)).verdict == "unavailable"


def test_a_failing_model_means_unavailable_not_approve():
    assert _judge(_LLM(error=RuntimeError("boom"))).verdict == "unavailable"


def test_the_verdict_prompt_is_versioned():
    from alphadesk.agents import contracts

    assert contracts.PROMPTS.active("research_verdict") is not None


# ---------------------------------------------------------------- facts the code verified (H15)
# The five cited rejects of the 2026-10-13 real startup run, as the model wrote them. Four disputed
# facts the code had already checked; one (VAML, a demerger) was right.
VERIFIED_2021 = {"sector": "Financials", "listing_date": "2021-11-15", "founded_year": 2008,
                 "age_at_listing": 13}


def test_a_reject_citing_a_wrong_listing_year_is_overruled_not_obeyed():
    """POLICYBZR: 'listed for over a decade ... founded in 2008 and listed in 2010' for a 2021 IPO.
    The claim names no topic; the year it states contradicts the verified listing date."""
    v = enforce_verdict(_raw("reject", [{"claim": "PB Fintech was founded in 2008 and listed in 2010",
                                         "cites": ["d1"]}], matches_query=False), DOCS,
                        verified=VERIFIED_2021)
    assert v.verdict == "flag" and v.downgraded_from == "reject"
    assert v.downgrade_reason == "contradicts a verified fact"
    assert v.concerns == [] and v.overruled[0]["fact"] == "listing_date"
    assert v.overruled[0]["claim"].endswith("listed in 2010"), "kept, visibly"


def test_a_reject_rejudging_the_age_rule_with_correct_years_is_overruled_by_its_topic():
    """LENSKART / MEDANTA: correct years, but the model re-applied the age rule itself (and got the
    arithmetic wrong). No year contradicts anything, so only the declared topic can catch it."""
    v = enforce_verdict(_raw("reject", [{"claim": "Incorporated in 2008, more than 20 years before "
                                         "2026", "about": "age_at_listing", "cites": ["d2"]}],
                             matches_query=False), DOCS, verified=VERIFIED_2021)
    assert v.verdict == "flag" and v.overruled[0]["fact"] == "age_at_listing"


def test_a_demerger_reject_still_removes_the_name():
    """VAML: incorporated 06.10.2023 for the Vedanta demerger. The listing route is what the code
    cannot check; the founding year it states agrees with the verified one. It must stay a reject."""
    vaml = {"sector": "Metals", "listing_date": "2026-06-15", "founded_year": 2023, "age_at_listing": 3}
    v = enforce_verdict(_raw("reject", [{"claim": "The company was incorporated on 06.10.2023 for the "
                                         "demerger of Vedanta's aluminium undertaking",
                                         "about": "listing_route", "cites": ["d2"]}],
                             matches_query=False), DOCS, verified=vaml)
    assert v.verdict == "reject" and v.overruled == []


def test_an_overruled_mismatch_does_not_upgrade_a_flag_on_an_unrelated_concern():
    """matches_query=false resting on a disputed listing year, plus a cited margin remark: the margin
    remark is a flag, not grounds to remove the name as 'not what was asked'."""
    v = enforce_verdict(_raw("flag", [{"claim": "Listed in 2010", "cites": ["d1"]},
                                      {"claim": "Margins fell", "about": "financials", "cites": ["d1"]}],
                             matches_query=False), DOCS, verified=VERIFIED_2021)
    assert v.verdict == "flag" and v.upgraded_from is None
    assert [c.claim for c in v.concerns] == ["Margins fell"]


def test_a_real_concern_beside_an_overruled_one_keeps_the_reject():
    v = enforce_verdict(_raw("reject", [{"claim": "Listed in 2010", "cites": ["d1"]},
                                        {"claim": "Auditor qualified the accounts",
                                         "about": "governance", "cites": ["d2"]}]),
                        DOCS, verified=VERIFIED_2021)
    assert v.verdict == "reject" and len(v.overruled) == 1


def test_the_refusal_a_fact_the_code_does_not_hold_cannot_be_used_to_overrule():
    """No listing date on file (an old name at the feed's floor, or no feed): research's claim about
    the listing year is the only evidence there is, and it stands."""
    v = enforce_verdict(_raw("reject", [{"claim": "Listed in 2010", "about": "listing_date",
                                         "cites": ["d1"]}]), DOCS, verified={"sector": "Financials"})
    assert v.verdict == "reject" and v.overruled == []


def test_the_listing_date_tolerance_is_a_year_either_side():
    """The feed's first trading day is not the official listing date: 2020 vs a 2021 first trade is
    not a contradiction; 2019 is."""
    near = Concern("Listed in December 2020", ["d1"])
    far = Concern("Listed in 2019", ["d1"])
    from alphadesk.agents.research_verdict import disputed_fact
    assert disputed_fact(near, VERIFIED_2021) is None
    assert disputed_fact(far, VERIFIED_2021) == "listing_date"


def test_a_cached_verdict_is_overruled_on_a_copy_never_in_place():
    """Cached verdicts are shared between requests. Applying the rule must not edit the original."""
    import copy

    from alphadesk.agents.research_verdict import overrule_verified
    original = Verdict(symbol="X", verdict="reject", concerns=[Concern("Listed in 2010", ["d1"])])
    dup = overrule_verified(copy.copy(original), VERIFIED_2021)
    assert dup.verdict == "flag" and original.verdict == "reject"
    assert original.concerns and original.overruled == []


def test_the_prompt_states_the_verified_facts_outside_the_untrusted_documents():
    from types import SimpleNamespace

    from alphadesk.agents.research_verdict import _render
    cand = SimpleNamespace(symbol="POLICYBZR", name="PB Fintech", sector="Financials", algo_rank=1,
                           probability=0.6, action="BUY", conviction=None, reason="r",
                           verified={**VERIFIED_2021, "listed_years_ago": 4.9})
    text = _render(cand, "Recently listed", list(DOCS.values()))
    head = text.split("DOCUMENTS:")[0]
    assert "VERIFIED BY CODE" in head and "listed: 2021-11-15" in head and "founded: 2008" in head
    assert "age when it listed: 13 years" in head
