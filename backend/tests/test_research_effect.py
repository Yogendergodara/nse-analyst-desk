"""Did research help? Rejected vs approved names, once their horizon has passed (P-9 stage 5).

Without this nobody knows whether the research stage improves picks or just adds noise and
cost, and "best result" is a claim that needs a number. The report says so plainly when it
cannot tell: a handful of verdicts, or none, is not a finding.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from alphadesk.data.store import MemoryStore
from alphadesk.services.research_effect import MIN_GROUP, research_effect_report

NOW = datetime(2026, 9, 29, tzinfo=timezone.utc)
DECIDED = NOW - timedelta(days=60)


class _Adapter:
    """Each symbol's forward path is set by the test: symbols in `falling` lose ~10%."""

    def __init__(self, falling=(), short=()):
        self.falling, self.short = set(falling), set(short)

    def history(self, symbol, days):
        end = pd.Timestamp(NOW - timedelta(days=1))
        idx = pd.bdate_range(end=end, periods=120, tz="UTC")
        drift = -0.004 if symbol in self.falling else 0.004
        prices = 100 * np.cumprod(np.full(len(idx), 1 + drift))
        frame = pd.DataFrame({"close": prices}, index=idx)
        return frame.iloc[-5:] if symbol in self.short else frame


def _row(symbol, verdict, request="r1", cached=False, decided=DECIDED):
    return {"request_id": request, "symbol": symbol, "algo_rank": 1, "probability": 0.6,
            "action": "WATCH", "verdict": verdict, "summary": "", "concerns": [], "uncited": [],
            "model": "m", "prompt_version": "v", "reading": "x", "reading_text": "x",
            "decided_at": decided.isoformat(), "cached": cached}


def _report(rows, adapter=None, **kw):
    store = MemoryStore()
    store.research_verdicts = rows
    return asyncio.run(research_effect_report(store, adapter or _Adapter(), now=NOW, **kw))


def test_with_no_verdicts_it_says_it_cannot_tell():
    out = _report([])
    assert out["measured"] is False and "no research verdicts" in out["reason"]


def test_a_few_verdicts_are_not_a_finding():
    rows = [_row(f"A{i}", "approve") for i in range(5)] + [_row(f"R{i}", "reject") for i in range(5)]
    out = _report(rows)
    assert out["measured"] is False and str(MIN_GROUP) in out["reason"]
    assert out["groups"]["passed"]["n"] == 5 and out["groups"]["rejected"]["n"] == 5


def test_when_rejected_names_really_did_worse_the_report_measures_it():
    rejected = [f"R{i}" for i in range(MIN_GROUP)]
    rows = [_row(f"A{i}", "approve") for i in range(MIN_GROUP)] + [_row(s, "reject") for s in rejected]
    out = _report(rows, _Adapter(falling=rejected))

    assert out["measured"] is True
    assert out["groups"]["passed"]["mean_pct"] > 0 > out["groups"]["rejected"]["mean_pct"]
    assert out["difference_pct"] > 0 and out["standard_error"] >= 0


def test_when_research_added_nothing_the_difference_is_about_zero():
    """The null: identical paths for both groups must not read as a research effect."""
    rows = [_row(f"A{i}", "approve") for i in range(MIN_GROUP)] + \
           [_row(f"R{i}", "reject") for i in range(MIN_GROUP)]
    out = _report(rows, _Adapter())
    assert out["measured"] is True and abs(out["difference_pct"]) < 1e-9


def test_a_flag_counts_as_passed_because_it_stays_in_the_list():
    rows = [_row(f"F{i}", "flag") for i in range(MIN_GROUP)] + \
           [_row(f"R{i}", "reject") for i in range(MIN_GROUP)]
    assert _report(rows)["groups"]["passed"]["n"] == MIN_GROUP


def test_verdicts_whose_horizon_has_not_passed_are_pending_not_counted():
    fresh = NOW - timedelta(days=3)
    rows = [_row(f"A{i}", "approve", decided=fresh) for i in range(10)]
    out = _report(rows)
    assert out["pending"] == 10 and out["groups"]["passed"]["n"] == 0


def test_a_name_without_enough_price_history_is_pending():
    out = _report([_row("SHORT", "approve")], _Adapter(short=["SHORT"]))
    assert out["pending"] == 1 and out["groups"]["passed"]["n"] == 0


def test_unavailable_and_cached_verdicts_are_not_evidence():
    """'Unavailable' is not an approval, and a cached verdict is the same judgement replayed,
    not a new one."""
    rows = [_row("A", "unavailable"), _row("B", "approve", cached=True)]
    out = _report(rows)
    assert out["groups"]["passed"]["n"] == 0 and out["unavailable"] == 1


def test_the_same_name_in_the_same_request_is_counted_once():
    rows = [_row("A", "approve"), _row("A", "approve")]
    assert _report(rows)["groups"]["passed"]["n"] == 1


def test_the_report_never_claims_more_than_one_uncorrected_comparison():
    out = _report([])
    assert "one comparison" in out["note"].lower()
