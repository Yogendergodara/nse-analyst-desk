"""Data completeness for a recent listing (found by the P-7 real run).

The headline failure: completeness was bars / 400, so the sessions BEFORE a company listed counted as
missing data, and every listing younger than 400 sessions was withheld as INSUFFICIENT_DATA ("price
history is 56% complete") - 4 of the 10 names in a real "top 10 startups" answer. The bar (95%) is
right; the measure was wrong. A stated listing date now sets how many sessions could exist, counted
from the benchmark's own sessions. No listing date: unchanged. It is never inferred from how much
history there is.
"""

from __future__ import annotations

import asyncio
from datetime import date

import pytest

from alphadesk.adapters.mock_nse import MockNSEAdapter
from alphadesk.domain import concepts as C
from alphadesk.services import cycle
from alphadesk.services import query_router as R

NEW = "ZZNEWCO"
SESSIONS = 120


class Listed(MockNSEAdapter):
    """The mock plus one company that listed SESSIONS benchmark sessions ago."""

    listing: date | None = None
    drop_inside = 0            # sessions missing inside the company's own life

    def universe(self):
        return super().universe() + [{"symbol": NEW, "name": "Newly Listed Co", "sector": "IT",
                                      "isin": "INE000ZZ0009"}]

    def history(self, symbol, days=400, as_of=None):
        if symbol == NEW:
            frame = super().history("TCS", 400).iloc[-SESSIONS:].copy()
            if self.drop_inside:
                frame = frame.drop(frame.index[10:10 + self.drop_inside])
            return frame
        return super().history(symbol, days, as_of)

    def fundamentals(self, symbol):
        return super().fundamentals("TCS" if symbol == NEW else symbol)

    def financials(self, symbol):
        return super().financials("TCS" if symbol == NEW else symbol)

    def listing_date(self, symbol):
        return self.listing if symbol == NEW else date(1996, 1, 1)


def _adapter(listing=True, drop_inside=0):
    adapter = Listed(80)
    adapter._params[NEW] = adapter._params["TCS"]
    first = super(Listed, adapter).history("TCS", 400).index[-SESSIONS]
    adapter.listing = first.date() if listing else None
    adapter.drop_inside = drop_inside
    return adapter


def _pipeline():
    C.register(C.Concept("preset.fresh_ct", "preset", read_as="fresh", min_history_bars=64))
    try:
        return R.route(C.QueryPlan("x", (C.ConceptUse("preset.fresh_ct"),)),
                       R.DataAvailability(frozenset({"sector"})))
    finally:
        del C.CATALOGUE["preset.fresh_ct"]


def _row(adapter):
    symbols = [u["symbol"] for u in adapter.universe()][:40] + [NEW]
    result = asyncio.run(cycle.run_cycle(adapter, symbols=symbols, candidate_limit=60,
                                         pipeline=_pipeline()))
    return next(q for q in result.ranked_queue if q["symbol"] == NEW)


def _withheld_for_completeness(row):
    return row["action"] == "INSUFFICIENT_DATA" and "complete" in row["reason"]


def test_a_complete_recent_listing_is_not_withheld_for_sessions_before_it_existed():
    row = _row(_adapter(listing=True))
    assert not _withheld_for_completeness(row), row["reason"]


def test_without_a_listing_date_nothing_changes_and_the_short_history_still_counts_as_missing():
    row = _row(_adapter(listing=False))
    assert _withheld_for_completeness(row), row["reason"]


def test_a_recent_listing_with_real_gaps_in_its_own_life_is_still_withheld():
    """10 of its 120 sessions missing = 92% complete, under the 95% bar."""
    row = _row(_adapter(listing=True, drop_inside=10))
    assert _withheld_for_completeness(row), row["reason"]
    assert "91.7%" in row["reason"] or "92" in row["reason"]


def test_the_expected_count_is_the_benchmark_sessions_since_listing():
    import pandas as pd

    bench = pd.Series(1.0, index=pd.bdate_range("2026-01-01", periods=300))
    assert cycle.expected_sessions(bench, bench.index[-50].date()) == 50
    assert cycle.expected_sessions(bench, None) == cycle.EXPECTED_BARS
    assert cycle.expected_sessions(bench, date(1996, 1, 1)) == cycle.EXPECTED_BARS
    with pytest.raises(TypeError):
        cycle.expected_sessions(bench, "2026-01-01")
