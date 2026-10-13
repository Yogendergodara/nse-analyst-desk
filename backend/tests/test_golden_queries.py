"""The golden query set (QUERY_ROUTING §11, G12).

~35 real user-style queries, each with the plan it SHOULD produce. Hermetic: the mock universe,
no model, the keyword reader only. It exists to catch the failure that is invisible in unit
tests - a reader change that makes one common phrasing read as something else.

Two kinds of entry:

* **Today** (`pending=None`): the reader must produce exactly this plan now.
* **Pending** (`pending="H21"`): the plan we WANT, which needs a concept or a reader feature that
  is not built. These are strict xfails: while the task is undone they fail as expected, and the
  moment the task lands the entry XPASSES, which fails the suite until someone removes the marker.
  That is the point - an unbuilt concept cannot be forgotten, and a built one cannot go
  unclaimed.

The plan is written as concept strings. Until the catalogue exists (H4) it is a projection of the
current `QueryReading`; the expected column is the target either way.

This does NOT run a real model: how a real LLM reads these is G12's second half and needs a
working key (see TRACKER).
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import query_reader as qr

UNIVERSE = get_adapter("mock", 502).universe()


def plan_of(reading) -> set[str]:
    """The concepts the current reader produced, as strings. Default horizon is not a concept."""
    f = reading.filters
    out = {f"filter.sector:{s}" for s in f.sectors}
    out |= {f"filter.industry:{i}" for i in f.industries}
    if f.size:
        out.add(f"filter.size:{f.size}")
    if getattr(f, "ownership", None):
        out.add(f"filter.ownership:{f.ownership}")
    out |= {f"company:{s}" for s in reading.names}
    out |= {f"constraint:{c.describe()}" for c in reading.intent.constraints}
    out |= set(f.tilts)
    if f.preset:
        out.add(f.preset)
    out |= set(getattr(f, "secondary_presets", []))
    if f.horizon != "swing":
        out.add(f"horizon:{f.horizon}")
    return out


def ignored_words(reading) -> set[str]:
    return {(i["text"] if isinstance(i, dict) else i.split(" (")[0].removeprefix("Ignored: "))
            .lower() for i in reading.to_dict()["ignored"]}


# (query, target plan, words that must be reported ignored, pending task or None)
GOLDEN: list[tuple[str, set[str], set[str], str | None]] = [
    # -- read correctly today ---------------------------------------------------------------
    ("top 10 mid tier companies", {"filter.size:mid"}, {"top"}, None),
    ("midcap ki best companies dikhao", {"filter.size:mid"}, {"best"}, None),
    ("top 10 chemical companies", {"filter.sector:Chemicals"}, {"top"}, None),
    ("large cap pharma", {"filter.sector:Pharma", "filter.size:large"}, set(), None),
    ("small cap telecom companies", {"filter.sector:Telecom", "filter.size:small"}, set(), None),
    ("low debt pharma", {"filter.sector:Pharma", "constraint:lowest debt equity"}, set(), None),
    ("mid cap IT with low debt",
     {"filter.sector:IT", "filter.size:mid", "constraint:lowest debt equity"}, set(), None),
    ("banking with roce above 15", {"filter.sector:Banking", "constraint:roce ≥ 15"}, set(), None),
    ("Reliance Industries", {"company:RELIANCE"}, set(), None),
    # A word that is not a filter is never a name filter (CHOLAFIN): nothing understood, all reported.
    ("invest", set(), {"invest"}, None),
    ("top 10 stocks", set(), {"top", "stocks"}, None),
    ("gold", set(), {"gold"}, None),
    # Nothing measurable behind these: reported, never used (§5.6).
    ("penny stocks", set(), {"penny"}, None),
    ("ESG stocks", set(), {"esg"}, None),
    ("stocks that will double", set(), {"double"}, None),

    # -- wanted, not built ------------------------------------------------------------------
    ("mid tire companies", {"filter.size:mid"}, set(), None),            # typo of 'tier'
    ("pharama companies", {"filter.sector:Pharma"}, set(), None),        # typo of 'pharma'
    ("large cap banks for the long term",
     {"filter.size:large", "filter.sector:Banking", "horizon:long"}, set(), None),
    ("PSU banks for the long term",
     {"filter.sector:Banking", "filter.ownership:psu", "horizon:long"}, set(), None),
    ("stocks for retirement", {"horizon:long"}, set(), None),
    ("intraday stocks for today", {"horizon:intraday"}, set(), None),
    ("top 10 startups to invest", {"preset.startup"}, {"top", "invest"}, None),
    ("top 10 new age tech companies", {"preset.startup", "filter.sector:Internet & Consumer Tech"},
     set(), None),
    ("best dividend stocks", {"preset.dividend"}, {"best"}, None),
    ("dividand paying large caps", {"preset.dividend", "filter.size:large"}, set(), None),
    ("safe stocks for beginners", {"preset.beginner"}, set(), None),
    ("beginner small cap", {"preset.beginner", "filter.size:small"}, set(), None),
    ("safe dividend stocks", {"preset.beginner", "preset.dividend"}, set(), None),
    ("momentum stocks", {"tilt.momentum"}, set(), None),
    ("cheap quality stocks", {"tilt.value", "tilt.quality"}, set(), None),
    ("defensive power stocks", {"filter.sector:Power", "tilt.defensive"}, set(), None),
    ("high growth IT under 30 PE",
     {"filter.sector:IT", "constraint:pe ≤ 30", "tilt.growth"}, set(), None),
    ("oversold auto stocks", {"filter.sector:Auto", "tilt.contrarian"}, set(), None),
    ("breakout FMCG stocks for swing trading",
     {"filter.sector:FMCG", "tilt.breakout"}, set(), None),
    ("stocks under 500 rupees", {"constraint:price ≤ 500"}, set(), None),
]


def _read(query: str):
    return asyncio.run(qr.read_query(query, UNIVERSE, llm_factory=None, tag_vocabulary=[]))


def _case(entry):
    query, plan, ignored, pending = entry
    marks = []
    if pending:
        marks.append(pytest.mark.xfail(strict=True, reason=f"needs {pending}"))
    return pytest.param(query, plan, ignored, id=f"{query}" + (f" [{pending}]" if pending else ""),
                        marks=marks)


@pytest.mark.parametrize("query,plan,ignored", [_case(e) for e in GOLDEN])
def test_the_query_reads_as_the_golden_plan(query, plan, ignored):
    """The headline failure: a phrasing users really type is read as something else, and nobody
    notices because each unit test only exercises the phrasings its author thought of."""
    reading = _read(query)
    assert plan_of(reading) == plan, f"{query!r} read as {sorted(plan_of(reading))}"
    assert ignored <= ignored_words(reading)


def test_the_golden_set_is_big_enough_and_has_no_duplicates():
    queries = [q.lower() for q, *_ in GOLDEN]
    assert len(queries) >= 30 and len(set(queries)) == len(queries)


def test_no_golden_query_is_answered_by_the_whole_universe():
    """Whatever the reading, resolving it must never return every company (the worst outcome:
    the universe presented as a result). Nothing understood means an empty, explained list."""
    from alphadesk.services.query_reader import resolve_reading

    for query, *_ in GOLDEN:
        reading = _read(query)
        eligible = asyncio.run(resolve_reading(reading, UNIVERSE, {}, None, {}))
        assert len(eligible.symbols) < len(UNIVERSE), query
