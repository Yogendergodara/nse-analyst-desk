"""The filtered Top 10: read the query, rank, research with backfill (P-9).

Every rule here is deterministic loop mechanics and is tested with fakes - no model, no
network. What is NOT verified is whether a real model reads queries well, researches
well, or tags companies well; see docs/TRACKER.md.
"""

from __future__ import annotations

import asyncio
import itertools

import pytest

from alphadesk.agents.research_verdict import Concern, Verdict
from alphadesk.services.filtered_top import (
    Candidate, Closest, Deps, Eligible, FilteredTopConfig, RankOutcome, VerdictCache,
    run_filtered_top,
)


class Reading:
    def __init__(self, text="Chemicals · Mid cap", signature="chem|mid", source="llm", ignored=()):
        self.read_as, self.signature, self.source = text, signature, source
        self.ignored, self.filters = list(ignored), {"sectors": ["Chemicals"], "size": "mid"}

    def to_dict(self):
        return {"text": self.read_as, "source": self.source, "ignored": self.ignored,
                "filters": self.filters}


def _cands(n, action="ACCUMULATE"):
    return [Candidate(symbol=f"C{i:02d}", name=f"Co {i}", sector="Chemicals", algo_rank=i + 1,
                      probability=0.9 - i * 0.01, action=action, conviction=60.0 - i,
                      reason="ok") for i in range(n)]


def _approve(c):
    return Verdict(symbol=c.symbol, verdict="approve", summary="fine")


def _reject(c):
    return Verdict(symbol=c.symbol, verdict="reject", summary="bad",
                   concerns=[Concern("Auditor qualified the accounts", ["d2"])])


class Harness:
    """Builds Deps around plain lists so each test states only what it cares about."""

    def __init__(self, n=20, reject=(), unavailable=False, eligible=None, closest=None,
                 unrankable=(), verdicts=None, delay=None, resume_after=None):
        self.n, self.reject, self.unavailable = n, set(reject), unavailable
        self.candidates = _cands(n)
        self.eligible_symbols = eligible if eligible is not None else [c.symbol for c in self.candidates]
        self.closest_result = closest
        self.unrankable = list(unrankable)
        self.calls: list[str] = []
        self.saved: list[dict] = []
        self.active = self.peak = 0
        self.verdicts = verdicts or {}
        self.delay = delay or (lambda c: 0)

    async def read(self, text):
        return Reading()

    async def resolve(self, reading):
        if not self.eligible_symbols:
            return Eligible(symbols=[], reason="no stock satisfies that query", emptied_by="size")
        return Eligible(symbols=list(self.eligible_symbols), reason="ok")

    async def closest(self, reading):
        return self.closest_result

    async def rank(self, symbols):
        wanted = set(symbols)
        return RankOutcome(candidates=[c for c in self.candidates if c.symbol in wanted],
                           unrankable=self.unrankable)

    async def research(self, c, reading):
        self.calls.append(c.symbol)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay(c))
            if c.symbol in self.verdicts:
                return self.verdicts[c.symbol]
            if self.unavailable:
                return Verdict(symbol=c.symbol, verdict="unavailable", summary="no model")
            return _reject(c) if c.symbol in self.reject else _approve(c)
        finally:
            self.active -= 1

    async def save(self, rows):
        self.saved.extend(rows)

    def deps(self, cache=None):
        return Deps(read=self.read, resolve=self.resolve, closest=self.closest, rank=self.rank,
                    research=self.research, save_verdicts=self.save,
                    cache=cache or VerdictCache(ttl_seconds=3600))


def _run(h, text="top 10 chemical mid-tier", cache=None, **cfg):
    config = FilteredTopConfig(**cfg)
    return asyncio.run(run_filtered_top(text, h.deps(cache), config))


def _syms(rows):
    return [r["symbol"] for r in rows]


# ------------------------------------------------------------ backfill (the headline)


def test_a_rejected_stock_is_replaced_by_the_next_ranked_and_the_list_still_reaches_ten():
    h = Harness(n=20, reject={"C02", "C05", "C08"})
    out = _run(h).to_dict()

    assert len(out["rows"]) == 10
    assert not {"C02", "C05", "C08"} & set(_syms(out["rows"]))
    assert out["label"].startswith("Top 10")
    assert sorted(r["symbol"] for r in out["rejected"]) == ["C02", "C05", "C08"]


def test_the_order_is_the_algorithms_whatever_order_research_finishes_in():
    """Research decides in or out, never the order. Make the top-ranked names the slowest."""
    h = Harness(n=20, delay=lambda c: (20 - c.algo_rank) * 0.002)
    out = _run(h).to_dict()
    assert [r["rank"] for r in out["rows"]] == list(range(1, 11))
    assert _syms(out["rows"]) == [f"C{i:02d}" for i in range(10)]


def test_a_reject_that_reaches_the_loop_without_a_citation_removes_nothing():
    """Defence in depth: even if a caller hands over an uncited reject, it is a flag."""
    bare = {"C01": Verdict(symbol="C01", verdict="reject", summary="meh", concerns=[])}
    out = _run(Harness(n=20, verdicts=bare)).to_dict()
    assert "C01" in _syms(out["rows"])
    row = next(r for r in out["rows"] if r["symbol"] == "C01")
    assert row["research"]["verdict"] == "flag"


def test_a_flag_keeps_the_stock_and_shows_the_concern_on_the_row():
    flag = {"C00": Verdict(symbol="C00", verdict="flag", summary="watch this",
                           concerns=[Concern("Margins fell", ["d1"])])}
    out = _run(Harness(n=20, verdicts=flag)).to_dict()
    row = out["rows"][0]
    assert row["symbol"] == "C00" and row["research"]["concerns"][0]["cites"] == ["d1"]


def test_researching_starts_with_slots_plus_spare_in_one_parallel_batch():
    h = Harness(n=20)
    _run(h, spare=2)
    assert len(h.calls) == 12
    assert h.peak > 1


def test_concurrency_is_bounded():
    h = Harness(n=30, delay=lambda c: 0.005)
    _run(h, concurrency=3)
    assert h.peak <= 3


def test_a_weak_sector_does_not_research_the_whole_universe():
    h = Harness(n=40, reject={f"C{i:02d}" for i in range(40)})
    out = _run(h, max_candidates=15).to_dict()
    assert len(h.calls) <= 15
    assert out["meta"]["researched"] <= 15 and out["rows"] == []


# --------------------------------------------------- refuse rather than widen


def test_when_the_queue_runs_out_it_says_seven_of_eleven_and_lists_the_rejections():
    h = Harness(n=11, reject={"C01", "C03", "C05", "C07"})
    out = _run(h).to_dict()

    assert len(out["rows"]) == 7
    assert "7" in out["label"] and "11" in out["label"] and "Top 10" not in out["label"]
    assert len(out["rejected"]) == 4 and all(r["concerns"][0]["cites"] for r in out["rejected"])
    assert out["meta"]["researched"] == 11


def test_fewer_than_fifteen_eligible_is_never_called_a_top_ten():
    out = _run(Harness(n=12)).to_dict()
    assert len(out["rows"]) == 10
    assert "Top 10" not in out["label"] and "ranked within 12" in out["label"]


def test_with_enough_eligible_but_too_few_passing_the_list_is_not_padded():
    h = Harness(n=20, reject={f"C{i:02d}" for i in range(20) if i % 2 == 0})
    out = _run(h).to_dict()

    assert len(out["rows"]) == 10                      # odd indices pass: 10 available
    h2 = Harness(n=20, reject={f"C{i:02d}" for i in range(20) if i % 3 != 0})
    out2 = _run(h2).to_dict()
    assert 0 < len(out2["rows"]) < 10
    assert "Top 10" not in out2["label"] and len(out2["rejected"]) > 0
    assert all(r["symbol"] in {f"C{i:02d}" for i in range(20)} for r in out2["rows"])


# ------------------------------------------------------------ always a result


def test_a_query_matching_nothing_returns_labelled_closest_matches_not_an_empty_page():
    closest = Closest(emptied_by="size", options=[
        {"dropped": "size", "label": "Chemicals of any size", "symbols": ["C01", "C02"]}])
    h = Harness(eligible=[], closest=closest)
    out = _run(h).to_dict()

    assert out["status"] == "no_exact_match"
    assert out["rows"] == [], "no non-matching name may appear in the main list"
    assert out["closest"]["emptied_by"] == "size"
    assert out["closest"]["options"][0]["symbols"] == ["C01", "C02"]
    assert "size" in out["message"]
    assert h.calls == [], "nothing is researched for a query with no exact matches"


def test_a_query_with_no_close_matches_at_all_still_answers_with_a_reason():
    out = _run(Harness(eligible=[], closest=None)).to_dict()
    assert out["rows"] == [] and out["message"] and out["closest"]["options"] == []


def test_no_request_returns_an_empty_response():
    for h in (Harness(n=20), Harness(n=3), Harness(eligible=[], closest=None)):
        out = _run(h).to_dict()
        assert out["label"] and out["message"] and out["read_as"]["text"]


def test_names_that_match_but_cannot_be_ranked_are_listed_apart_with_the_reason():
    unrankable = [{"symbol": "ZZ1", "reason": "below liquidity floor"}]
    out = _run(Harness(n=20, unrankable=unrankable)).to_dict()
    assert out["unrankable"] == unrankable
    assert "ZZ1" not in _syms(out["rows"])


# ------------------------------------------------------------ the echo + labels


def test_the_reading_of_the_query_is_echoed_back():
    out = _run(Harness(n=20)).to_dict()
    assert out["read_as"]["text"] == "Chemicals · Mid cap"
    assert out["read_as"]["source"] == "llm"
    assert out["read_as"]["filters"]["size"] == "mid"


def test_eligible_researched_passed_and_buyable_counts_are_reported():
    h = Harness(n=20, reject={"C00"})
    h.candidates[1].action = "WATCH"
    meta = _run(h).to_dict()["meta"]
    assert meta["eligible"] == 20 and meta["passed"] >= 10 and meta["buyable_now"] == 9


def test_a_forensic_veto_still_shows_as_avoid_even_if_research_approves():
    h = Harness(n=20)
    h.candidates[0].action, h.candidates[0].reason = "AVOID", "accounting veto: Beneish M-score"
    row = _run(h).to_dict()["rows"][0]
    assert row["symbol"] == "C00" and row["action"] == "AVOID"
    assert "accounting veto" in row["reason"] and row["research"]["verdict"] == "approve"


def test_insufficient_data_shows_no_conviction_number():
    h = Harness(n=20)
    h.candidates[0].action, h.candidates[0].conviction = "INSUFFICIENT_DATA", None
    assert _run(h).to_dict()["rows"][0]["conviction"] is None


# ------------------------------------------------------------------ LLM down


def test_with_research_unavailable_the_ranked_list_is_still_returned_and_says_so():
    out = _run(Harness(n=20, unavailable=True)).to_dict()

    assert len(out["rows"]) == 10 and out["rejected"] == []
    assert all(r["research"]["verdict"] == "unavailable" for r in out["rows"])
    assert out["meta"]["research_available"] is False
    assert "research unavailable" in out["label"].lower()


# ----------------------------------------------------------- cache + storage


def test_a_repeat_request_makes_zero_new_research_calls():
    cache = VerdictCache(ttl_seconds=3600)
    first = Harness(n=20)
    _run(first, cache=cache)
    second = Harness(n=20)
    out = _run(second, cache=cache).to_dict()

    assert second.calls == [] and len(out["rows"]) == 10
    assert out["meta"]["cache_hits"] > 0


def test_a_different_reading_does_not_reuse_the_verdict():
    """'Is this a chemical company?' has a different answer for a different question."""
    cache = VerdictCache(ttl_seconds=3600)
    _run(Harness(n=20), cache=cache)

    class Other(Harness):
        async def read(self, text):
            return Reading("Pharma", "pharma|any")

    other = Other(n=20)
    _run(other, cache=cache)
    assert len(other.calls) > 0


def test_an_unavailable_verdict_is_never_cached():
    cache = VerdictCache(ttl_seconds=3600)
    _run(Harness(n=20, unavailable=True), cache=cache)
    retry = Harness(n=20)
    _run(retry, cache=cache)
    assert len(retry.calls) == 12


def test_the_cache_expires():
    cache = VerdictCache(ttl_seconds=0)
    _run(Harness(n=20), cache=cache)
    again = Harness(n=20)
    _run(again, cache=cache)
    assert len(again.calls) == 12


def test_every_verdict_is_stored_with_the_algorithms_rank_and_the_reading():
    h = Harness(n=20, reject={"C02"})
    _run(h)

    assert len(h.saved) == len(h.calls)
    row = next(r for r in h.saved if r["symbol"] == "C02")
    assert row["verdict"] == "reject" and row["algo_rank"] == 3 and row["concerns"]
    assert row["reading"] == "chem|mid" and row["request_id"]
    assert {r["request_id"] for r in h.saved} == {row["request_id"]}


# -------------------------------------------------------------- time budget


def test_when_the_budget_runs_out_it_returns_what_passed_and_can_be_resumed():
    ticks = itertools.count()
    clock = lambda: next(ticks) * 100.0           # every look at the clock costs 100 s  # noqa: E731
    h = Harness(n=20, reject={"C02", "C05", "C08"})
    config = FilteredTopConfig(time_budget_s=90, concurrency=6)

    part = asyncio.run(run_filtered_top("q", h.deps(), config, clock=clock))
    out = part.to_dict()
    assert out["status"] == "partial" and out["meta"]["pending"] > 0
    assert len(out["rows"]) < 10 and "still" in out["label"].lower()

    done = asyncio.run(part.resume()).to_dict()
    assert done["status"] == "ok" and len(done["rows"]) == 10
    assert not {"C02", "C05", "C08"} & set(_syms(done["rows"]))
