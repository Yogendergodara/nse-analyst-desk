"""Agent contract tests (GAPS AG-2 … AG-13)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from alphadesk.agents.contracts import (
    CURRENT_SCHEMA_VERSION, MAX_FACTS_PER_PACK, BreakerRegistry,
    BreakerState, CircuitBreaker, ConsentRegistry, ConsentScope, DecisionRecord,
    MemoryProvenance, PromptRegistry, SchemaError, UserMemoryConsent, call_with_timeout,
    cap_facts, detect_memory_poisoning, dossier_to_facts, drop_stale_facts, evidence_hash,
    fact_priority, migrate_agent_output, replay_decision, resolve_conflicting_facts,
    validate_schema_version,
)
from alphadesk.domain.types import EvidencePack, Fact, MemoryItem, Regime


def _now():
    return datetime.now(timezone.utc)


def _fact(id_: str, metric: str, value=1.0, age_days: int = 0) -> Fact:
    return Fact(id=id_, metric=metric, value=value, src="t",
                as_of=_now() - timedelta(days=age_days))


def _pack(facts: list[Fact], memories: list[MemoryItem] | None = None) -> EvidencePack:
    return EvidencePack(
        symbol="TCS", agent="technical", as_of=_now(), regime=Regime.NEUTRAL,
        sector="IT", facts=facts, memories=memories or [],
    )


# ==================================================== AG-2 schema versioning


def test_a_v1_output_migrates_to_v2():
    migrated = migrate_agent_output(
        {"score": 70, "key_points": ["broke the 200-EMA", "volume 2x"]}, "1.0"
    )
    assert migrated["schema_version"] == "2.0"
    assert all(isinstance(p, dict) for p in migrated["key_points"])


def test_migrated_legacy_claims_never_acquire_fabricated_citations():
    """A v1 claim had no citations. Inventing them would launder it."""
    migrated = migrate_agent_output({"key_points": ["something"]}, "1.0")
    assert migrated["key_points"][0]["cites"] == []
    assert migrated["key_points"][0]["legacy_uncited"] is True


def test_migrating_to_the_same_version_is_a_no_op():
    payload = {"score": 70}
    assert migrate_agent_output(payload, "2.0", "2.0") is payload


def test_an_unknown_schema_is_refused():
    with pytest.raises(SchemaError, match="unknown schema"):
        migrate_agent_output({}, "0.5")


def test_output_without_a_version_is_treated_as_v1():
    assert validate_schema_version({"score": 70}) == "1.0"


def test_an_unrecognised_declared_version_is_rejected():
    with pytest.raises(SchemaError, match="does not know"):
        validate_schema_version({"schema_version": "99.0"})


# ======================================================= AG-3 prompt registry


def test_prompts_are_versioned_and_checksummed():
    registry = PromptRegistry()
    first = registry.register("technical", "You analyse price action.", note="initial")
    second = registry.register("technical", "You analyse price action and volume.")

    assert first.checksum != second.checksum
    assert registry.active("technical").version == second.version


def test_a_prompt_can_be_rolled_back():
    registry = PromptRegistry()
    first = registry.register("technical", "original")
    registry.register("technical", "regrettable rewrite")

    registry.rollback("technical", first.version)
    assert registry.active("technical").body == "original"


def test_rolling_back_to_an_unknown_version_fails_loudly():
    registry = PromptRegistry()
    registry.register("technical", "x")
    with pytest.raises(KeyError):
        registry.rollback("technical", "v99")


def test_history_marks_the_active_version():
    registry = PromptRegistry()
    registry.register("technical", "a")
    registry.register("technical", "b")
    history = registry.history("technical")
    assert [h["active"] for h in history] == [False, True]


def test_the_fingerprint_changes_when_any_prompt_changes():
    """A run must be able to name the exact prompts that produced it."""
    registry = PromptRegistry()
    registry.register("technical", "a")
    registry.register("risk", "b")
    before = registry.fingerprint()

    registry.register("risk", "b modified")
    assert registry.fingerprint() != before


def test_an_unregistered_agent_has_no_active_prompt():
    assert PromptRegistry().active("nobody") is None


# ============================================== AG-4 / AG-5 timeouts, breakers


async def test_a_slow_tool_is_cut_off_at_its_own_budget():
    """A whole-agent deadline is not enough: one call can eat all of it."""

    async def slow():
        await asyncio.sleep(5)

    result, error = await call_with_timeout("slow_tool", slow, timeout=0.05)
    assert result is None
    assert "exceeded its" in error


async def test_a_fast_tool_returns_normally():
    async def quick():
        return {"ok": True}

    result, error = await call_with_timeout("quick", quick, timeout=1.0)
    assert result == {"ok": True} and error is None


async def test_a_failing_tool_reports_rather_than_raising():
    async def broken():
        raise RuntimeError("vendor down")

    result, error = await call_with_timeout("broken", broken, timeout=1.0)
    assert result is None and "vendor down" in error


def test_the_breaker_opens_after_repeated_failures():
    breaker = CircuitBreaker("news_api", failure_threshold=3)
    for _ in range(3):
        breaker.record_failure("timeout")

    assert breaker.state is BreakerState.OPEN
    allowed, reason = breaker.allows()
    assert not allowed and "failing fast" in reason


def test_an_open_breaker_rejects_without_calling():
    """The point: a dead vendor must not consume the cycle budget."""
    breaker = CircuitBreaker("news_api", failure_threshold=1)
    breaker.record_failure("down")

    for _ in range(10):
        breaker.allows()
    assert breaker.rejected == 10


def test_a_success_resets_the_failure_count():
    breaker = CircuitBreaker("news_api", failure_threshold=3)
    breaker.record_failure("blip")
    breaker.record_failure("blip")
    breaker.record_success()
    assert breaker.failures == 0 and breaker.state is BreakerState.CLOSED


def test_the_breaker_half_opens_after_the_reset_window():
    breaker = CircuitBreaker("news_api", failure_threshold=1,
                             reset_after=timedelta(seconds=0))
    breaker.record_failure("down")
    allowed, _ = breaker.allows()
    assert allowed and breaker.state is BreakerState.HALF_OPEN


def test_a_failed_probe_reopens_the_circuit():
    breaker = CircuitBreaker("news_api", failure_threshold=1,
                             reset_after=timedelta(seconds=0))
    breaker.record_failure("down")
    breaker.allows()
    breaker.record_failure("still down")
    assert breaker.state is BreakerState.OPEN


def test_successful_probes_close_the_circuit():
    breaker = CircuitBreaker("news_api", failure_threshold=1,
                             reset_after=timedelta(seconds=0), half_open_successes=2)
    breaker.record_failure("down")
    breaker.allows()
    breaker.record_success()
    breaker.record_success()
    assert breaker.state is BreakerState.CLOSED


async def test_an_open_breaker_short_circuits_the_call():
    breaker = CircuitBreaker("t", failure_threshold=1)
    breaker.record_failure("down")
    called = {"n": 0}

    async def never():
        called["n"] += 1

    result, error = await call_with_timeout("t", never, 1.0, breaker)
    assert result is None and "circuit open" in error
    assert called["n"] == 0, "the call must not be made at all"


def test_the_registry_reports_open_circuits():
    registry = BreakerRegistry()
    registry.get("news", failure_threshold=1).record_failure("down")
    registry.get("technical")

    assert registry.open_circuits == ["news"]
    assert registry.snapshot()["news"]["state"] == "open"


# ======================================= AG-7 / AG-9 evidence pack integrity


def test_a_duplicate_metric_is_resolved_to_the_newer_value():
    stale = _fact("f1", "rsi14", 55.0, age_days=2)
    fresh = _fact("f2", "rsi14", 61.0, age_days=0)

    kept, conflicts = resolve_conflicting_facts([stale, fresh])
    assert len(kept) == 1 and kept[0].value == 61.0
    assert conflicts[0]["metric"] == "rsi14"


def test_non_conflicting_facts_pass_through():
    facts = [_fact("f1", "rsi14"), _fact("f2", "adx14")]
    kept, conflicts = resolve_conflicting_facts(facts)
    assert len(kept) == 2 and conflicts == []


def test_stale_facts_are_dropped_rather_than_cited_as_current():
    facts = [_fact("f1", "rsi14", age_days=0), _fact("f2", "pe", age_days=10)]
    fresh, stale = drop_stale_facts(facts, _now())
    assert [f.metric for f in fresh] == ["rsi14"]
    assert "pe" in stale[0]


def test_an_oversized_pack_is_trimmed_by_priority():
    """An unbounded pack reintroduces the latency problem it was built to solve."""
    facts = (
        [_fact(f"f{i}", f"filler_{i}") for i in range(60)]
        + [_fact("critical", "surveillance_block", "under ASM")]
    )
    kept, dropped = cap_facts(facts, limit=MAX_FACTS_PER_PACK)

    assert len(kept) == MAX_FACTS_PER_PACK
    assert any(f.metric == "surveillance_block" for f in kept), "a veto must survive"
    assert dropped


def test_a_small_pack_is_untouched():
    facts = [_fact("f1", "rsi14")]
    kept, dropped = cap_facts(facts)
    assert kept == facts and dropped == []


def test_vetoes_and_levels_outrank_filler():
    assert fact_priority("surveillance_block") < fact_priority("rsi14")
    assert fact_priority("stop_loss") < fact_priority("pe")
    assert fact_priority("unknown_metric") == 5


def test_identical_inputs_hash_identically():
    a = _pack([_fact("f1", "rsi14", 61.2)])
    b = _pack([_fact("f1", "rsi14", 61.2)])
    b.as_of = a.as_of
    b.facts[0].as_of = a.facts[0].as_of
    assert evidence_hash(a) == evidence_hash(b)


def test_a_changed_value_changes_the_hash():
    a = _pack([_fact("f1", "rsi14", 61.2)])
    b = _pack([_fact("f1", "rsi14", 62.0)])
    b.as_of = a.as_of
    assert evidence_hash(a) != evidence_hash(b)


def test_fact_order_does_not_affect_the_hash():
    first = [_fact("f1", "rsi14", 61.2), _fact("f2", "adx14", 27.0)]
    second = list(reversed(first))
    a, b = _pack(first), _pack(second)
    b.as_of = a.as_of
    assert evidence_hash(a) == evidence_hash(b)


# ============================================================ AG-6 replay


def _record(**kw) -> DecisionRecord:
    base = dict(
        run_id="r1", symbol="TCS", agent="technical", evidence_hash="abc123",
        prompt_version="v1", prompt_checksum="chk1", model="claude-sonnet-5",
        schema_version=CURRENT_SCHEMA_VERSION, output={"score": 72, "stance": "bullish"},
    )
    base.update(kw)
    return DecisionRecord(**base)


def test_a_reproducible_decision_reports_a_match():
    pack = _pack([_fact("f1", "rsi14", 61.2)])
    registry = PromptRegistry()
    prompt = registry.register("technical", "body")

    record = _record(evidence_hash=evidence_hash(pack), prompt_version=prompt.version,
                     prompt_checksum=prompt.checksum)
    result = replay_decision(record, pack, prompt, {"score": 72, "stance": "bullish"})

    assert result.matches
    assert "fully reproducible" in result.explanation


def test_changed_data_is_reported_as_the_reason():
    pack = _pack([_fact("f1", "rsi14", 99.0)])
    record = _record(evidence_hash="different")
    result = replay_decision(record, pack, None)

    assert not result.matches
    assert "underlying data has changed" in result.explanation


def test_an_edited_prompt_is_detected_even_at_the_same_version():
    """Editing a prompt in place makes every past decision unexplainable."""
    pack = _pack([_fact("f1", "rsi14", 61.2)])
    registry = PromptRegistry()
    prompt = registry.register("technical", "edited body")

    record = _record(evidence_hash=evidence_hash(pack), prompt_version=prompt.version,
                     prompt_checksum="oldchecksum")
    result = replay_decision(record, pack, prompt)

    assert not result.matches
    assert "edited in place" in result.explanation


def test_a_stale_schema_is_flagged_before_comparison():
    pack = _pack([_fact("f1", "rsi14", 61.2)])
    record = _record(evidence_hash=evidence_hash(pack), schema_version="1.0")
    result = replay_decision(record, pack, None)
    assert "migrate before comparing" in result.explanation


def test_non_determinism_on_identical_inputs_is_surfaced():
    pack = _pack([_fact("f1", "rsi14", 61.2)])
    registry = PromptRegistry()
    prompt = registry.register("technical", "body")

    record = _record(evidence_hash=evidence_hash(pack), prompt_version=prompt.version,
                     prompt_checksum=prompt.checksum)
    result = replay_decision(record, pack, prompt, {"score": 55, "stance": "neutral"})

    assert not result.matches
    assert "non-determinism" in result.explanation


# ============================================== AG-11 dossier into fact space


class _Citation:
    def __init__(self, path, source, tier=1):
        self.claim_path = path
        self.source_name = source
        self.tier = tier
        self.published_at = _now()


class _Dossier:
    version = 3
    bull_case = ["margin expansion guided", "order book at a record"]
    bear_case = ["valuation is stretched"]
    red_flags: list[str] = []
    citations = [
        _Citation("bull_case[0]", "NSE announcements"),
        _Citation("bear_case[0]", "Moneycontrol", tier=2),
    ]


def test_cited_dossier_claims_become_citable_facts():
    """Injected as prose, a research claim gets stripped by the validator - the
    dossier's whole contribution silently discarded."""
    facts = dossier_to_facts(_Dossier())
    ids = [f["id"] for f in facts]

    assert ids == ["d1", "d2"]
    assert facts[0]["value"] == "margin expansion guided"
    assert "research.dossier v3" in facts[0]["src"]


def test_an_uncited_dossier_claim_never_enters_the_fact_space():
    facts = dossier_to_facts(_Dossier())
    assert "order book at a record" not in [f["value"] for f in facts]


def test_source_tier_is_carried_through():
    facts = dossier_to_facts(_Dossier())
    assert facts[0]["source_tier"] == 1 and facts[1]["source_tier"] == 2


def test_no_dossier_yields_no_facts():
    assert dossier_to_facts(None) == []


# ================================= AG-10 / AG-12 memory provenance & poisoning


def _provenance(**kw) -> MemoryProvenance:
    base = dict(
        memory_id="m1", written_by="nightly_scorer",
        derived_from=["o1", "o2", "o3", "o4"], evidence_count=4,
        first_seen=_now() - timedelta(days=60), last_confirmed=_now(),
    )
    base.update(kw)
    return MemoryProvenance(**base)


def test_a_memory_carries_src_and_as_of_like_a_fact():
    """AG-10: a memory without provenance is indistinguishable from an assertion."""
    citation = _provenance().as_citation()
    assert citation["src"] == "memory.nightly_scorer"
    assert citation["as_of"] and citation["evidence_count"] == 4


def test_a_well_supported_memory_raises_no_flags():
    assert detect_memory_poisoning(_provenance(), confidence=0.7) == []


def test_a_memory_with_no_supporting_outcomes_is_flagged():
    problems = detect_memory_poisoning(
        _provenance(derived_from=[], evidence_count=0), confidence=0.8
    )
    assert any("no supporting outcomes" in p for p in problems)


def test_thin_evidence_is_flagged():
    problems = detect_memory_poisoning(
        _provenance(derived_from=["o1"], evidence_count=1), confidence=0.5
    )
    assert any("supporting observations" in p for p in problems)


def test_evidence_from_a_single_run_is_flagged():
    problems = detect_memory_poisoning(
        _provenance(derived_from=["o1", "o1", "o1", "o1"]), confidence=0.7
    )
    assert any("one run" in p for p in problems)


def test_confidence_cannot_outrun_the_evidence():
    problems = detect_memory_poisoning(
        _provenance(derived_from=["o1", "o2", "o3"], evidence_count=3), confidence=0.95
    )
    assert any("exceeds the" in p for p in problems)


def test_a_rapid_reversal_is_flagged():
    problems = detect_memory_poisoning(
        _provenance(first_seen=_now() - timedelta(days=2), supersedes="m0"),
        confidence=0.6,
    )
    assert any("reversed" in p for p in problems)


# ============================================================ AG-13 consent


def test_nothing_is_inferred_without_consent():
    """Inferring preferences from behaviour silently is the problem."""
    registry = ConsentRegistry()
    allowed, reason = registry.may_write("u1", "inferred")
    assert not allowed and "no consent" in reason


def test_explicit_consent_permits_stated_preferences_only():
    registry = ConsentRegistry()
    registry.get("u1").grant(ConsentScope.EXPLICIT_ONLY)

    assert registry.may_write("u1", "explicit")[0]
    allowed, reason = registry.may_write("u1", "inferred")
    assert not allowed and "was not agreed" in reason


def test_behavioural_consent_permits_inference():
    registry = ConsentRegistry()
    registry.get("u1").grant(ConsentScope.BEHAVIOURAL)
    assert registry.may_write("u1", "inferred")[0]


def test_consent_can_be_withdrawn():
    consent = UserMemoryConsent(user_id="u1")
    consent.grant(ConsentScope.BEHAVIOURAL)
    assert consent.active

    consent.withdraw()
    assert not consent.active
    assert not consent.permits("explicit")[0]


def test_the_default_is_no_consent():
    assert ConsentRegistry().get("new_user").scope is ConsentScope.NONE
