"""The deterministic router (QUERY_ROUTING §7, H6).

A pure function: the same plan and the same data availability give the same pipeline, byte for byte.
What can break and would matter: hidden state making two identical queries route differently; a
concept whose data is missing being applied anyway; a tilt that survives a horizon it contradicts; a
concept that can switch off a safety gate; the LLM's reading changing the algorithm.
"""

from __future__ import annotations

import asyncio

import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import profiles as P
from alphadesk.algo import size_profiles as S
from alphadesk.domain import concepts as C
from alphadesk.services import query_reader as qr
from alphadesk.services import query_router as R

UNIVERSE = get_adapter("mock", 502).universe()
FULL = R.DataAvailability(frozenset({"sector", "market_cap", "size_cutoffs", "company_tags",
                                     "pe", "debt_equity", "roce", "rev_growth_yoy",
                                     "profit_growth_yoy", "return_6m", "promoter_pledge"}))


def route(text: str, data: R.DataAvailability = FULL) -> R.Pipeline:
    reading = asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))
    return R.route(reading.plan, data)


@pytest.fixture
def fake_presets():
    """Two presets that exist only for the test, removed afterwards."""
    made = []
    for pid, questions in (("preset.alpha", ("is the alpha safe?",)), ("preset.beta", ("is beta safe?"))):
        made.append(C.Concept(pid, "preset", triggers=(), profile=pid, research_questions=tuple(
            [questions] if isinstance(questions, str) else questions),
            eligibility=(f"{pid}.rule",), read_as=pid.split(".")[1]))
        C.register(made[-1])
        P.PRESET_PROFILES[pid] = P.Profile(pid, {"quality": 0.5, "value": 0.5}, source="test")
    yield
    for concept in made:
        del C.CATALOGUE[concept.id]
        del P.PRESET_PROFILES[concept.id]


def test_the_same_plan_routes_to_the_same_pipeline_byte_for_byte():
    a, b = route("top 10 mid cap chemical companies"), route("top 10 mid cap chemical companies")
    assert a.pipeline_hash == b.pipeline_hash and a.to_dict() == b.to_dict()
    assert a.pipeline_hash != route("top 10 large cap chemical companies").pipeline_hash


def test_a_sector_only_query_keeps_todays_ranker_order_and_the_default_weights():
    p = route("top 10 chemical companies")
    assert p.profile.id == "default" and p.order_by == "ranker"


def test_a_size_only_query_is_ordered_by_that_bands_profile_not_the_rankers():
    """The headline failure (H1): 'top 10 mid tier' ordered by the technical score of today."""
    p = route("top 10 mid tier companies")
    assert p.profile.weights == S.SIZE_PROFILES["mid"].weights
    assert p.order_by == "profile_score" and p.size_band == "mid" and "size_gate:mid" in p.gates


def test_a_size_that_cannot_be_classified_is_reported_and_does_not_borrow_a_profile():
    no_size = R.DataAvailability(FULL.available - {"size_cutoffs"},
                                 {"size_cutoffs": "the AMFI list has expired"})
    p = route("top 10 mid tier companies", no_size)
    assert p.profile.id == "default" and p.size_band is None
    assert p.unavailable == ({"id": "filter.size", "why": "the AMFI list has expired"},)


def test_size_tilt_and_horizon_compose_in_the_documented_order():
    """'long-term mid-cap chemical growth stocks': size.mid weights, blended with the growth tilt,
    then the long-horizon multipliers (§5.7.3)."""
    p = route("long term mid cap chemical growth stocks")
    expected = P.build_profile(S.SIZE_PROFILES["mid"], ["tilt.growth"], "long")
    assert p.profile.weights == pytest.approx(expected.weights)
    assert p.horizon == "long" and p.tilts == ("tilt.growth",)
    assert p.order_by == "profile_score"


def test_intraday_is_refused_with_no_fallback_ranking():
    p = route("intraday stocks for today")
    assert p.refusal and "daily data only" in p.refusal
    assert p.profile is None and p.order_by is None


def test_a_third_tilt_is_ignored_and_a_technical_tilt_does_not_survive_a_long_horizon():
    plan = C.QueryPlan("x", tuple(C.ConceptUse(t) for t in
                                  ("tilt.growth", "tilt.value", "tilt.quality")))
    p = R.route(plan, FULL)
    assert p.tilts == ("tilt.growth", "tilt.value")
    assert any(i["text"] == "tilt.quality" for i in p.ignored)

    C.register(C.Concept("tilt.fake_breakout", "tilt", tilt={"momentum": 1.0}, technical=True,
                         read_as="breakout"))
    try:
        p = R.route(C.QueryPlan("x", (C.ConceptUse("tilt.fake_breakout"), C.ConceptUse("horizon.long"))), FULL)
        assert p.tilts == () and any("short-term signal" in i["why"] for i in p.ignored)
    finally:
        del C.CATALOGUE["tilt.fake_breakout"]


def test_two_presets_the_first_is_primary_and_the_second_only_adds_eligibility(fake_presets):
    plan = C.QueryPlan("x", (C.ConceptUse("preset.alpha"), C.ConceptUse("preset.beta")))
    p = R.route(plan, FULL)
    assert p.preset == "preset.alpha" and p.profile.weights == P.PRESET_PROFILES["preset.alpha"].weights
    assert p.secondary_eligibility == ("preset.beta.rule",) and p.eligibility == ("preset.alpha.rule",)
    assert set(p.research_questions) == {"is the alpha safe?", "is beta safe?"}


def test_an_explicit_size_beats_a_preset_but_the_presets_rules_stay(fake_presets):
    plan = C.QueryPlan("x", (C.ConceptUse("preset.alpha"), C.ConceptUse("filter.size", {"band": "small"})))
    p = R.route(plan, FULL)
    assert p.size_band == "small" and p.preset == "preset.alpha"
    assert p.profile.id.startswith("preset.alpha")                 # a preset's profile wins over the band's
    assert p.eligibility == ("preset.alpha.rule",)
    assert any("size" in c and "overridden" in c for c in p.conflicts)
    assert "size_gate:small" in p.gates                            # the band's junk gate still applies


def test_the_safety_gates_are_on_in_every_pipeline_and_no_concept_can_remove_them(fake_presets):
    texts = ["top 10 chemical companies", "top 10 mid tier companies", "momentum stocks",
             "long term small cap value stocks", "cheap quality stocks"]
    pipelines = [route(t) for t in texts]
    pipelines.append(R.route(C.QueryPlan("x", (C.ConceptUse("preset.alpha"),)), FULL))
    for p in pipelines:
        assert set(R.ALWAYS_ON_GATES) <= set(p.gates), p.read_as


def test_a_concept_whose_data_is_missing_is_unavailable_not_applied():
    no_pe = R.DataAvailability(FULL.available - {"pe"}, {"pe": "no P/E in the feed"})
    plan = C.QueryPlan("x", (C.ConceptUse("constraint.pe", {"operator": "<=", "value": 20.0}),))
    p = R.route(plan, no_pe)
    assert p.unavailable and p.unavailable[0]["id"] == "constraint.pe"
    assert "constraint.pe" not in p.applied


def test_an_id_that_is_not_in_the_catalogue_cannot_change_the_route():
    base = route("top 10 chemical companies")
    plan = C.QueryPlan("x", (*base_plan_uses("top 10 chemical companies"),
                             C.ConceptUse("algorithm.garch"), C.ConceptUse("weights.value_100")))
    p = R.route(plan, FULL)
    assert p.profile.weights == base.profile.weights and p.applied == base.applied
    assert {i["text"] for i in p.ignored} >= {"algorithm.garch", "weights.value_100"}


def base_plan_uses(text):
    return asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[])).plan.concepts


def test_the_pipeline_says_how_the_list_was_ranked_in_words():
    assert "mid" in route("top 10 mid tier companies").ranked_for.lower()
    assert "growth" in route("high growth IT").ranked_for.lower()
    assert route("top 10 chemical companies").ranked_for.lower().startswith("default")
