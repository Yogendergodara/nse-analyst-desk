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
    Verdict, enforce_verdict, ResearchVerdictAgent,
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
