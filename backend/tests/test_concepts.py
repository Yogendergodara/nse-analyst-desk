"""The concept catalogue and QueryPlan (QUERY_ROUTING §4, §8.4; H4).

Behaviour that matters: a model cannot smuggle an algorithm, a weight, a threshold or a ticker into
a plan; a plan hashes the same every time; horizon words become a horizon instead of leftover
words; and the catalogue cannot contain two concepts that fight over one phrase.
"""

from __future__ import annotations

import asyncio

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.domain import concepts
from alphadesk.services import query_reader as qr

UNIVERSE = get_adapter("mock", 502).universe()


def _read(text, llm=None):
    factory = (lambda: llm) if llm is not None else None
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=factory, tag_vocabulary=[]))


class ScriptedLLM:
    enabled = True

    def __init__(self, reply):
        self.reply = reply

    async def complete_json(self, **_):
        return self.reply, 1


def test_a_model_cannot_choose_algorithms_weights_thresholds_or_tickers():
    """The headline failure (§8.4): the model returns a plan naming an algorithm, a weight, a number
    the user never stated, and a ticker. None of it may reach the plan."""
    uses, ignored = concepts.validate_uses([
        {"id": "algorithm.garch"},                                        # not a concept
        {"id": "filter.size", "params": {"band": "mid", "weights": {"value": 1.0}}},   # undeclared
        {"id": "filter.size", "params": {"band": "huge"}},                # outside the values
        {"id": "constraint.pe", "params": {"operator": "<=", "value": 12}},   # a number the user must state
        {"id": "filter.company", "params": {"symbol": "RELIANCE"}},       # a ticker
        {"id": "filter.size", "params": {"band": "mid"}},                 # the one valid thing
    ])
    assert [(u.id, u.params) for u in uses] == [("filter.size", {"band": "mid"})]
    assert len(ignored) == 5


def test_a_model_reading_with_extra_fields_keeps_only_the_catalogue_fields():
    reading = _read("top 10 mid tier companies", ScriptedLLM(
        {"sectors": [], "industries": [], "size": {"value": "mid", "quote": "mid tier"}, "horizon": None,
         "algorithm": "garch", "weights": {"value": 1}, "tickers": ["RELIANCE"]}))
    assert reading.plan.ids() == ["filter.size"]
    assert len([i for i in reading.ignored if "is not something a reading may contain" in i]) == 3


def test_the_plan_of_a_reading_is_the_same_every_time_and_differs_when_the_meaning_does():
    a, b = _read("top 10 mid tier companies").plan, _read("top 10 mid tier companies").plan
    other = _read("top 10 large cap companies").plan
    assert a.plan_hash == b.plan_hash and a.plan_hash != other.plan_hash
    assert a.get("filter.size")[0].params == {"band": "mid"}


def test_horizon_words_become_a_horizon_not_leftover_words():
    for text, horizon in [("stocks for retirement", "long"), ("chemical stocks for the long term", "long"),
                          ("intraday stocks for today", "intraday"),
                          ("pharma medium term", "positional")]:
        reading = _read(text)
        assert reading.filters.horizon == horizon, text
        assert f"horizon.{horizon}" in reading.plan.ids()
        assert reading.sources["horizon"] == "keywords"
        left = " ".join(reading.ignored).lower()
        assert "long" not in left and "term" not in left and "today" not in left, left


def test_the_default_horizon_is_not_a_concept():
    assert not any(i.startswith("horizon.") for i in _read("chemical companies").plan.ids())


def test_no_phrase_triggers_two_concepts():
    seen: dict[str, str] = {}
    for concept in concepts.CATALOGUE.values():
        for phrase in concept.triggers:
            assert phrase not in seen, f"{phrase!r} triggers both {seen[phrase]} and {concept.id}"
            seen[phrase] = concept.id


def test_constraints_and_company_matches_are_never_offered_to_the_model():
    offered = {c.id for c in concepts.of_kind("constraint", llm_only=True)}
    offered |= {c.id for c in concepts.of_kind("filter", llm_only=True)}
    assert "filter.company" not in offered and not any(i.startswith("constraint.") for i in offered)
