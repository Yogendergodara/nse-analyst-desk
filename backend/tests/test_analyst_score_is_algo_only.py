"""The model never scores a stock. Not even when it is switched on.

`run_analyst` used to take `score` straight from the LLM's JSON output,
clamped 0-100. That number feeds `conviction` in `chief.fuse` and from there
the BUY/ACCUMULATE/WATCH/AVOID action shown on every pick — exactly the kind
of number this project's own rule reserves for `algo/`: "no model scores a
stock, orders a list, or invents a ticker." A model asked for a 0-100 score
produces one whether or not the evidence supports it, and nothing downstream
can tell a calibrated number from a plausible-sounding one.

The fix: the score is always `algo_verdict`'s, LLM on or off. The model
contributes stance, cited reasoning, risks and its own confidence — judgement
and prose, never the number.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from alphadesk.agents import analysts
from alphadesk.domain.types import EvidencePack, Fact, Regime


class _StubLLM:
    """Returns whatever score the test wants — the point is that it is ignored."""

    def __init__(self, payload: dict, enabled: bool = True):
        self._payload = payload
        self.enabled = enabled

    async def complete_json(self, **kwargs):
        return self._payload, 42


def _now():
    return datetime.now(timezone.utc)


def _pack(**facts) -> EvidencePack:
    return EvidencePack(
        symbol="TCS",
        agent="technical",
        as_of=_now(),
        regime=Regime.NEUTRAL,
        sector="IT",
        facts=[
            Fact(id=f"f-{k}", metric=k, value=v, src="t", as_of=_now())
            for k, v in facts.items()
        ],
    )


def _run(coro):
    return asyncio.run(coro)


def test_the_llms_score_is_discarded_in_favour_of_the_algo_score(monkeypatch):
    """The headline case. The model claims 97; the algorithm's own reading of
    the same facts must be what actually reaches the verdict."""
    pack = _pack(close_vs_ema200=-8.0)  # a bearish fact, algorithmically
    algo_score = analysts.algo_verdict("technical", pack).score

    monkeypatch.setattr(
        analysts, "get_llm", lambda: _StubLLM({"score": 97, "confidence": 0.9})
    )

    verdict, _ = _run(analysts.run_analyst("technical", pack))

    assert verdict.score == algo_score
    assert verdict.score != 97


def test_a_model_that_omits_score_entirely_changes_nothing():
    """Not asking for it and not receiving it land on the same number."""
    pack = _pack(close_vs_ema200=5.0)
    algo_score = analysts.algo_verdict("technical", pack).score

    verdict, _ = _direct(pack, {"confidence": 0.6})

    assert verdict.score == algo_score


def _direct(pack, payload):
    import alphadesk.agents.analysts as mod

    original = mod.get_llm
    mod.get_llm = lambda: _StubLLM(payload)
    try:
        return asyncio.run(mod.run_analyst("technical", pack))
    finally:
        mod.get_llm = original


def test_the_model_still_controls_stance_and_reasoning_but_not_confidence(monkeypatch):
    """The fix must not turn the LLM path into the algo path wearing a
    disguise - judgement and prose are exactly what it should still supply."""
    pack = _pack(close_vs_ema200=3.0)
    fact_id = pack.facts[0].id

    monkeypatch.setattr(
        analysts,
        "get_llm",
        lambda: _StubLLM(
            {
                "score": 10,  # ignored
                "confidence": 0.83,
                "stance": "bullish",
                "key_points": [{"claim": "clears its 200-EMA", "cites": [fact_id]}],
                "risks": ["valuation is stretched"],
            }
        ),
    )

    verdict, report = _run(analysts.run_analyst("technical", pack))

    # Confidence is a weight inside conviction, so it is the algorithm's number now
    # (NEXT_FIXES F-2): the model's 0.83 is ignored.
    assert verdict.confidence == analysts.algo_verdict("technical", pack).confidence
    assert verdict.confidence != pytest.approx(0.83)
    assert verdict.stance == "bullish"
    assert verdict.risks == ["valuation is stretched"]
    assert verdict.source == "llm"
    assert not report.rejected


def test_an_out_of_range_model_confidence_is_ignored_not_clamped(monkeypatch):
    pack = _pack(close_vs_ema200=1.0)
    monkeypatch.setattr(
        analysts, "get_llm", lambda: _StubLLM({"confidence": 4.0})
    )

    verdict, _ = _run(analysts.run_analyst("technical", pack))

    assert verdict.confidence == analysts.algo_verdict("technical", pack).confidence
    assert 0.0 <= verdict.confidence <= 1.0


def test_a_disabled_llm_returns_the_algo_verdict_unmodified():
    pack = _pack(close_vs_ema200=-2.0)
    baseline = analysts.algo_verdict("technical", pack)

    verdict, _ = _direct_disabled(pack)

    assert verdict.score == baseline.score
    assert verdict.source == baseline.source


def _direct_disabled(pack):
    import alphadesk.agents.analysts as mod

    original = mod.get_llm
    mod.get_llm = lambda: _StubLLM({}, enabled=False)
    try:
        return asyncio.run(mod.run_analyst("technical", pack))
    finally:
        mod.get_llm = original


def test_a_failed_llm_call_falls_back_to_the_same_algo_score(monkeypatch):
    """The fallback path and the primary path must agree when both run on the
    same facts - a failure should degrade quality, not change the number in a
    way the success path would not also have produced."""
    pack = _pack(close_vs_ema200=6.0)
    algo_score = analysts.algo_verdict("technical", pack).score

    class _Failing:
        enabled = True

        async def complete_json(self, **kwargs):
            raise ValueError("bad json from the model")

    monkeypatch.setattr(analysts, "get_llm", lambda: _Failing())

    verdict, _ = _run(analysts.run_analyst("technical", pack))

    assert verdict.score == algo_score
    assert verdict.source == "algo"
