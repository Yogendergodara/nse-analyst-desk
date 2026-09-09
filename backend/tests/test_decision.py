"""Decision-layer tests (P3): fusion, vetoes, shrinkage, critic."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from alphadesk.agents.chief import BASE_WEIGHTS, _weights, fuse
from alphadesk.agents.critic import algo_critique
from alphadesk.domain.types import (
    Action, AgentVerdict, Claim, IndicatorSet, Regime, RiskProfile, ScripStatus,
)


def _ind(**kw) -> IndicatorSet:
    base = dict(
        symbol="TEST", ts=datetime.now(timezone.utc), close=1000.0, rsi14=58, macd=2.0,
        macd_signal=1.0, macd_hist=1.0, ema20=980, ema50=950, ema200=900, atr14=20,
        adx14=28, bb_upper=1050, bb_lower=950, vwap=1000, volume_ratio_20d=1.8,
        rel_strength=6.0, dist_from_52w_high=-3.0, realised_vol=28.0,
    )
    base.update(kw)
    return IndicatorSet(**base)


def _verdicts(scores: dict[str, float], cited: bool = True, conf: float = 0.7):
    return [
        AgentVerdict(
            agent=a, symbol="TEST", score=s, confidence=conf,
            key_points=[Claim(claim="evidence", cites=["f1"])] if cited else [],
        )
        for a, s in scores.items()
    ]


def _risk(**kw) -> RiskProfile:
    base = dict(
        symbol="TEST", entry=1000.0, stop_loss=960.0, target1=1080.0, target2=1140.0,
        risk_reward=2.0, atr_pct=2.0, forecast_vol=30.0, suggested_qty=10,
        capital_at_risk=400.0, warnings=[],
    )
    base.update(kw)
    return RiskProfile(**base)


OK_STATUS = ScripStatus(symbol="TEST", avg_turnover_20d=1e9, impact_cost=0.05)


# ------------------------------------------------------------------ fusion


def test_conviction_is_accuracy_weighted_not_a_plain_average():
    verdicts = _verdicts({"technical": 90, "fundamental": 50, "news": 50, "macro": 50, "risk": 50})
    d = fuse(verdicts, _risk(), OK_STATUS, Regime.RISK_ON)
    plain = sum(v.score for v in verdicts) / len(verdicts)
    # technical carries the highest weight in risk-on, so the fused score must exceed the mean
    assert d.conviction > plain


def test_dispersion_penalises_conviction():
    agree = fuse(_verdicts({"technical": 70, "fundamental": 70, "news": 70, "macro": 70, "risk": 70}),
                 _risk(), OK_STATUS, Regime.NEUTRAL)
    split = fuse(_verdicts({"technical": 95, "fundamental": 45, "news": 90, "macro": 40, "risk": 70}),
                 _risk(), OK_STATUS, Regime.NEUTRAL)
    assert split.dispersion > agree.dispersion
    assert split.conviction < agree.conviction, "disagreement must cost conviction"


def test_insufficient_coverage_yields_watch():
    verdicts = _verdicts({"technical": 90, "fundamental": 85})
    for v in verdicts:
        v.abstain = True
    d = fuse(verdicts, _risk(), OK_STATUS, Regime.NEUTRAL)
    assert d.action is Action.WATCH and "coverage" in d.veto_reason


@pytest.mark.parametrize(
    "status,expected",
    [
        (ScripStatus(symbol="T", avg_turnover_20d=1e9, asm_stage="ST-I"), "ASM"),
        (ScripStatus(symbol="T", avg_turnover_20d=1e9, fno_ban=True), "F&O"),
        (ScripStatus(symbol="T", avg_turnover_20d=1e9, at_circuit=True), "circuit"),
    ],
)
def test_surveillance_vetoes_override_any_score(status, expected):
    """No score, however high, may override a hard veto."""
    d = fuse(_verdicts({a: 99 for a in
                        ["technical", "fundamental", "news", "macro", "risk"]}),
             _risk(), status, Regime.RISK_ON)
    assert d.action is Action.AVOID
    assert expected.lower() in d.veto_reason.lower()


def test_risk_reward_floor_is_enforced():
    d = fuse(_verdicts({a: 90 for a in ["technical", "fundamental", "news", "macro", "risk"]}),
             _risk(risk_reward=1.2), OK_STATUS, Regime.RISK_ON)
    assert d.action is Action.WATCH and "risk-reward" in d.veto_reason


def test_zero_position_size_blocks_the_trade():
    d = fuse(_verdicts({a: 90 for a in ["technical", "fundamental", "news", "macro", "risk"]}),
             _risk(suggested_qty=0), OK_STATUS, Regime.RISK_ON)
    assert d.action is Action.WATCH and "size" in d.veto_reason


def test_risk_analyst_rejection_is_a_veto():
    v = _verdicts({"technical": 95, "fundamental": 90, "news": 85, "macro": 80, "risk": 15})
    d = fuse(v, _risk(), OK_STATUS, Regime.RISK_ON)
    assert d.action is Action.AVOID and "risk analyst" in d.veto_reason


# ------------------------------------------------------------------ shrinkage


def test_small_samples_are_shrunk_toward_the_prior():
    """STAT-2/3 - twelve observations must not swing the weights."""
    prior = BASE_WEIGHTS[Regime.NEUTRAL]["technical"]
    thin = _weights(Regime.NEUTRAL, {"technical": {"n": 12, "weight": 3.0}})
    rich = _weights(Regime.NEUTRAL, {"technical": {"n": 500, "weight": 3.0}})

    assert abs(thin["technical"] - prior) < abs(rich["technical"] - prior)
    assert rich["technical"] == 3.0, "a large sample should be trusted outright"
    assert prior < thin["technical"] < 3.0


def test_no_learned_weights_falls_back_to_the_prior():
    assert _weights(Regime.RISK_OFF, None) == BASE_WEIGHTS[Regime.RISK_OFF]


# ------------------------------------------------------------------ critic


def test_critic_flags_uncited_evidence():
    v = _verdicts({"technical": 80, "fundamental": 75, "news": 70, "macro": 65, "risk": 60},
                  cited=False)
    c = algo_critique(v, _risk(), _ind(), OK_STATUS, dispersion=8)
    assert c.penalty > 0
    assert any("without citing" in x for x in c.concerns)


def test_critic_flags_chasing_an_extended_move():
    v = _verdicts({"technical": 85, "fundamental": 70, "news": 70, "macro": 70, "risk": 65})
    c = algo_critique(v, _risk(), _ind(rsi14=82, dist_from_52w_high=-0.5), OK_STATUS, dispersion=8)
    assert any("RSI" in x for x in c.concerns)
    assert c.penalty >= 12


def test_critic_flags_volatility_that_makes_the_stop_a_coin_flip():
    v = _verdicts({"technical": 80, "fundamental": 70, "news": 70, "macro": 70, "risk": 60})
    c = algo_critique(v, _risk(forecast_vol=70), _ind(), OK_STATUS, dispersion=8)
    assert any("volatility" in x for x in c.concerns)


def test_critic_flags_a_single_analyst_carrying_the_thesis():
    v = _verdicts({"technical": 95, "fundamental": 50, "news": 48, "macro": 52, "risk": 55})
    c = algo_critique(v, _risk(), _ind(), OK_STATUS, dispersion=18)
    assert any("rests almost entirely" in x for x in c.concerns)


def test_critic_flags_suspiciously_perfect_agreement():
    v = _verdicts({"technical": 70, "fundamental": 70, "news": 71, "macro": 70, "risk": 70})
    c = algo_critique(v, _risk(), _ind(), OK_STATUS, dispersion=0.4)
    assert any("agree almost exactly" in x for x in c.concerns)


def test_critic_stays_quiet_on_a_clean_setup():
    v = _verdicts({"technical": 72, "fundamental": 64, "news": 58, "macro": 66, "risk": 70})
    c = algo_critique(v, _risk(), _ind(), OK_STATUS, dispersion=10)
    assert c.severity == "none" and c.penalty == 0


def test_critic_penalty_is_capped():
    """Even a uniformly bad setup cannot remove more than 25 points."""
    v = _verdicts({"technical": 95, "fundamental": 40, "news": 40, "macro": 40, "risk": 40},
                  cited=False)
    c = algo_critique(
        v, _risk(forecast_vol=80, target1=1400),
        _ind(rsi14=85, dist_from_52w_high=-0.2),
        ScripStatus(symbol="T", avg_turnover_20d=1e6, impact_cost=0.6),
        dispersion=25,
    )
    assert c.penalty == 25.0 and c.severity == "serious" and c.blocks
