"""Publication gate and portfolio limit tests (GAPS R-1 … R-7, §9.4)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from alphadesk.algo.publication import (
    ACTION_DEFINITIONS, MAX_DAILY_LOSS, MAX_PORTFOLIO_DRAWDOWN, Action, KillSwitch,
    assess_portfolio_risk, assess_readiness, correlation_fallback, decide_publication,
    dossier_freshness_conflict, gap_risk_haircut, parametric_var,
)


def _ready(**kw) -> object:
    base = dict(
        symbol="TCS", completeness=1.0, bars_available=400,
        last_bar_ts=datetime.now(timezone.utc), analyst_coverage=5,
        has_fundamentals=True, has_news=True, market_open=True,
    )
    base.update(kw)
    return assess_readiness(**base)


# ===================================================== R-1 action definitions


def test_every_action_carries_a_definition():
    """R-1: an action a user cannot hold the system to is not a contract."""
    for action in Action:
        definition = ACTION_DEFINITIONS[action]
        assert definition["meaning"] and definition["implies"]
        assert definition["conviction"]


def test_insufficient_data_is_defined_as_an_absence_not_a_weak_view():
    definition = ACTION_DEFINITIONS[Action.INSUFFICIENT_DATA]
    assert "absence of a recommendation" in definition["implies"]


# =========================================================== R-3 / R-4 readiness


def test_complete_data_is_publishable():
    assert _ready().publishable


def test_incomplete_history_blocks_publication():
    readiness = _ready(completeness=0.80)
    assert not readiness.publishable
    assert any("complete" in p for p in readiness.problems)


def test_too_few_bars_for_a_200_period_average_blocks_publication():
    readiness = _ready(bars_available=120)
    assert not readiness.publishable
    assert any("200-period" in p for p in readiness.problems)


def test_a_stale_price_during_an_open_market_blocks_publication():
    """R-3: the quiet failure that follows every vendor outage."""
    readiness = _ready(last_bar_ts=datetime.now(timezone.utc) - timedelta(hours=2))
    assert not readiness.publishable
    assert any("minutes old" in p for p in readiness.problems)


def test_a_stale_price_is_fine_when_the_market_is_closed():
    readiness = _ready(
        last_bar_ts=datetime.now(timezone.utc) - timedelta(hours=14), market_open=False
    )
    assert readiness.publishable


def test_thin_analyst_coverage_blocks_publication():
    readiness = _ready(analyst_coverage=2)
    assert not readiness.publishable
    assert any("analysts" in p for p in readiness.problems)


def test_no_price_data_at_all_is_reported():
    readiness = _ready(last_bar_ts=None)
    assert any("no price data" in p for p in readiness.problems)


# ============================================================= R-2 / R-5 / R-6


def test_missing_data_yields_its_own_state_not_a_weak_watch():
    """R-5. Conflating 'we do not know' with 'we are unenthusiastic' is the bug."""
    decision = decide_publication(80.0, _ready(completeness=0.5))
    assert decision.action is Action.INSUFFICIENT_DATA
    assert decision.conviction == 0.0
    assert decision.blocked_by == "data_readiness"
    assert not decision.actionable


def test_high_conviction_with_full_data_publishes_a_buy():
    decision = decide_publication(82.0, _ready())
    assert decision.action is Action.BUY and decision.actionable


def test_moderate_conviction_publishes_accumulate():
    assert decide_publication(66.0, _ready()).action is Action.ACCUMULATE


def test_conviction_below_the_floor_is_never_published_as_actionable():
    decision = decide_publication(40.0, _ready())
    assert not decision.actionable
    assert decision.blocked_by == "conviction"


def test_very_low_conviction_becomes_avoid():
    assert decide_publication(20.0, _ready()).action is Action.AVOID


def test_a_hard_veto_beats_any_conviction():
    decision = decide_publication(95.0, _ready(), veto_reason="under ASM surveillance")
    assert decision.action is Action.AVOID
    assert decision.blocked_by == "hard_veto"
    assert "ASM" in decision.reason


def test_a_thin_risk_reward_downgrades_to_watch():
    decision = decide_publication(85.0, _ready(), risk_reward=1.2)
    assert decision.action is Action.WATCH
    assert decision.blocked_by == "risk_reward"


def test_a_closed_market_adds_a_note_rather_than_hiding_the_pick():
    """R-6: the levels are a plan for the next session, not something to act on."""
    decision = decide_publication(80.0, _ready(market_open=False), market_status="closed")
    assert decision.action is Action.BUY
    assert decision.market_note and "gap away" in decision.market_note


def test_an_open_market_carries_no_note():
    assert decide_publication(80.0, _ready()).market_note is None


def test_the_kill_switch_stops_new_entries():
    decision = decide_publication(90.0, _ready(), portfolio_halted=True)
    assert decision.action is Action.WATCH
    assert decision.blocked_by == "kill_switch"


# ================================================================ R-7 freshness


def test_a_stale_dossier_conflicts_with_a_short_horizon():
    conflict = dossier_freshness_conflict("swing", dossier_age_days=90)
    assert conflict and "no longer hold" in conflict


def test_a_fresh_dossier_raises_no_conflict():
    assert dossier_freshness_conflict("swing", dossier_age_days=10) is None


def test_a_long_horizon_tolerates_an_older_dossier():
    assert dossier_freshness_conflict("positional", dossier_age_days=90) is None


def test_no_dossier_is_not_a_conflict():
    assert dossier_freshness_conflict("swing", None) is None


# ===================================================== §9.4 portfolio limits


def test_a_healthy_book_breaches_nothing():
    assessment = assess_portfolio_risk(-3.0, -0.5, 2.0, {"IT": 25.0})
    assert not assessment.halt and not assessment.breaches


def test_breaching_the_drawdown_limit_halts_the_system():
    """The behavioural failure: a system in drawdown keeps issuing confident
    recommendations, each reasonable on its own."""
    assessment = assess_portfolio_risk(-18.0, -1.0, 2.0, {})
    assert assessment.halt
    assert "drawdown" in assessment.halt_reason
    assert MAX_PORTFOLIO_DRAWDOWN == -15.0


def test_a_large_daily_loss_halts_the_system():
    assessment = assess_portfolio_risk(-5.0, -7.0, 2.0, {})
    assert assessment.halt and "today's loss" in assessment.halt_reason
    assert MAX_DAILY_LOSS == -5.0


def test_concentration_warns_but_does_not_halt():
    """Only capital-preservation limits stop the system."""
    assessment = assess_portfolio_risk(-2.0, -0.5, 2.0, {"IT": 65.0})
    assert not assessment.halt
    assert any(b.name == "sector:IT" for b in assessment.breaches)
    assert all(b.severity == "warn" for b in assessment.breaches)


def test_an_oversized_position_is_flagged():
    assessment = assess_portfolio_risk(-2.0, -0.5, 2.0, {}, {"TCS": 40.0})
    assert any(b.name == "position:TCS" for b in assessment.breaches)


def test_excess_var_warns():
    assessment = assess_portfolio_risk(-2.0, -0.5, 8.0, {})
    assert any(b.name == "var_95" for b in assessment.breaches)
    assert not assessment.halt


# ============================================================== kill switch


def test_the_kill_switch_engages_and_is_sticky():
    switch = KillSwitch()
    assert switch.engage("drawdown -18%")
    assert switch.engaged
    assert not switch.engage("another reason"), "already engaged is a no-op"


def test_clearing_requires_an_explicit_acknowledgement():
    """Auto-resuming when a metric ticks back defeats the purpose."""
    switch = KillSwitch()
    switch.engage("drawdown -18%")
    assert switch.clear(acknowledged_by="ops@example.com")
    assert not switch.engaged
    assert switch.history[-1]["by"] == "ops@example.com"


def test_clearing_an_unengaged_switch_is_a_no_op():
    assert not KillSwitch().clear("someone")


def test_the_switch_keeps_its_history():
    switch = KillSwitch()
    switch.engage("first")
    switch.clear("ops")
    switch.engage("second")
    assert len(switch.history) == 3


# ========================================================= §9.4 methodology


def test_parametric_var_states_its_assumption():
    rng = np.random.default_rng(3)
    var, caveat = parametric_var(rng.normal(0, 0.02, 500))
    assert var > 0 and "normal assumption" in caveat


def test_fat_tails_are_called_out():
    """Reporting a normal-assumption VaR on fat-tailed returns without saying so
    is the number that gets people hurt."""
    rng = np.random.default_rng(5)
    fat = np.concatenate([rng.normal(0, 0.01, 480), rng.normal(0, 0.15, 20)])
    _, caveat = parametric_var(fat)
    assert "heavier" in caveat


def test_var_needs_history():
    var, caveat = parametric_var(np.array([0.01, -0.01]))
    assert var == 0.0 and "insufficient" in caveat


def test_short_history_assumes_full_correlation():
    """Returning a confident correlation from 12 observations is worse than
    returning nothing - it will be used for diversification."""
    value, note = correlation_fallback(observations=12)
    assert value == 1.0 and "conservative" in note


def test_sufficient_history_uses_the_real_estimate():
    assert correlation_fallback(observations=200) == (None, None)


def test_high_overnight_volatility_reduces_the_position():
    adjusted, note = gap_risk_haircut(overnight_vol_pct=6.0, position_pct=10.0)
    assert adjusted < 10.0
    assert "cannot protect across a gap" in note


def test_modest_overnight_volatility_needs_no_haircut():
    adjusted, note = gap_risk_haircut(overnight_vol_pct=1.5, position_pct=10.0)
    assert adjusted == 10.0 and "no haircut" in note


def test_the_haircut_is_capped():
    adjusted, _ = gap_risk_haircut(overnight_vol_pct=50.0, position_pct=10.0)
    assert adjusted >= 5.0, "even extreme volatility cannot halve twice"
