"""The model may not change a number or remove an analyst (CLAUDE.md, NEXT_FIXES F-1 / F-2).

Two side doors existed. An analyst's self-reported `confidence` was a weight inside
conviction, and an LLM `abstain` removed the analyst - so a cautious model deleted a stock
silently (fewer than 3 active analysts became WATCH with conviction 0.0). The model writes
judgement and prose; the score, the confidence and whether the analyst counts are the
algorithm's.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from alphadesk.agents import analysts
from alphadesk.agents.chief import fuse
from alphadesk.algo import evidence, risk as riskmod
from alphadesk.domain.types import IndicatorSet, Regime, ScripStatus

NOW = datetime(2026, 9, 29, tzinfo=timezone.utc)
IND = IndicatorSet(
    symbol="TCS", ts=NOW, close=1000.0, rsi14=58, macd=2.0, macd_signal=1.0, macd_hist=1.0,
    ema20=980, ema50=950, ema200=900, atr14=20, adx14=28, bb_upper=1050, bb_lower=950,
    vwap=1000, volume_ratio_20d=1.8, rel_strength=6.0, dist_from_52w_high=-3.0, realised_vol=28.0,
)
RISK = riskmod.build_profile(IND, [], 30.0)
STATUS = ScripStatus(symbol="TCS", avg_turnover_20d=1e9)
AGENTS = ["technical", "fundamental", "news", "macro", "risk"]


def _pack(agent):
    return evidence.build(agent=agent, ind=IND, patterns=[], factors=None, risk=RISK,
                          status=STATUS, regime=Regime.NEUTRAL, regime_detail={}, sector="IT")


class _LLM:
    enabled = True

    def __init__(self, **reply):
        self.reply = {"stance": "bullish", "key_points": [], "risks": [], **reply}

    async def complete_json(self, **kw):
        return dict(self.reply), 5


def _verdicts(monkeypatch, **reply):
    monkeypatch.setattr(analysts, "get_llm", lambda *a, **k: _LLM(**reply))
    return [asyncio.run(analysts.run_analyst(a, _pack(a)))[0] for a in AGENTS]


def test_changing_the_models_self_reported_confidence_changes_no_conviction(monkeypatch):
    low = _verdicts(monkeypatch, confidence=0.01)
    high = _verdicts(monkeypatch, confidence=0.99)

    assert [v.confidence for v in low] == [v.confidence for v in high]
    a = fuse(low, RISK, STATUS, Regime.NEUTRAL)
    b = fuse(high, RISK, STATUS, Regime.NEUTRAL)
    assert a.conviction == b.conviction and a.action == b.action


def test_the_confidence_is_the_algorithms_own(monkeypatch):
    verdicts = _verdicts(monkeypatch, confidence=0.99)
    for agent, verdict in zip(AGENTS, verdicts):
        assert verdict.confidence == analysts.algo_verdict(agent, _pack(agent)).confidence


def test_a_model_that_abstains_does_not_remove_the_analyst(monkeypatch):
    """Abstain means 'no prose', not 'no analyst'."""
    polite = _verdicts(monkeypatch, abstain=False)
    shy = _verdicts(monkeypatch, abstain=True)

    assert [v.abstain for v in shy] == [v.abstain for v in polite]
    assert fuse(shy, RISK, STATUS, Regime.NEUTRAL).conviction == \
        fuse(polite, RISK, STATUS, Regime.NEUTRAL).conviction


def test_the_score_is_still_the_algorithms(monkeypatch):
    verdicts = _verdicts(monkeypatch, score=99)
    for agent, verdict in zip(AGENTS, verdicts):
        assert verdict.score == analysts.algo_verdict(agent, _pack(agent)).score


def test_the_model_may_still_write_the_stance_and_the_prose(monkeypatch):
    """The point is to remove the number, not the judgement."""
    verdicts = _verdicts(monkeypatch, stance="bearish", risks=["thin volumes"])
    assert all(v.stance == "bearish" and v.risks == ["thin volumes"] for v in verdicts)
