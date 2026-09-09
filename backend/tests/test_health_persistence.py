"""A dip is not a decline (and a decline is not a dip).

`health.score` read only *levels*: price against its stop, health against a
threshold. A level cannot tell you whether a fall persists, so the verdict sold
every temporary pullback and bought every dip that kept falling. Both mistakes
are invisible on the day they are made, which is why the old logic looked
reasonable.

The three estimators that answer the missing question already existed in
`algo/signals.py` and were called only by the *buy* side. Nothing on the sell
side referenced them.

What is worth testing is not that the wiring runs, but that it changes the
answer in the two directions it was built for and - the part that actually
protects anyone - that it stays silent when the data cannot support a claim.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import health
from alphadesk.domain.types import IndicatorSet, PersistenceView, Position, Verdict

SEED = 20260902


def _position(**overrides) -> Position:
    base = dict(
        id="p-1",
        user_id="u-1",
        symbol="TESTCO",
        qty=100,
        avg_price=100.0,
        opened_at=datetime.now(timezone.utc),
    )
    base.update(overrides)
    return Position(**base)


def _indicators(close: float, **overrides) -> IndicatorSet:
    base = dict(
        symbol="TESTCO",
        ts=datetime.now(timezone.utc),
        close=close,
        rsi14=50.0,
        macd=0.0,
        macd_signal=0.0,
        macd_hist=0.0,
        ema20=close,
        ema50=close,
        ema200=close,
        atr14=close * 0.02,
        adx14=20.0,
        bb_upper=close * 1.05,
        bb_lower=close * 0.95,
        vwap=close,
        volume_ratio_20d=1.0,
        rel_strength=0.0,
        dist_from_52w_high=-5.0,
        realised_vol=25.0,
    )
    base.update(overrides)
    return IndicatorSet(**base)


# --------------------------------------------------------------------- series


def _mean_reverting(n: int = 260, half_life: float = 5.0, seed: int = SEED) -> pd.Series:
    """An OU path: deviations decay, so a fall is temporary by construction."""
    rng = np.random.default_rng(seed)
    phi = 0.5 ** (1.0 / half_life)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, 1.0)
    return pd.Series(100.0 + x)


def _persistent_decline(n: int = 260, seed: int = SEED) -> pd.Series:
    """A flat regime, then a genuine downward shift that never recovers.

    Built multiplicatively so the path stays positive — an additive drift walks
    a 100-rupee stock through zero, which is not a decline, it is bad data.
    """
    rng = np.random.default_rng(seed)
    half = n // 2
    returns = np.concatenate(
        [rng.normal(0.0, 0.004, half), rng.normal(-0.010, 0.004, n - half)]
    )
    return pd.Series(100.0 * np.exp(np.cumsum(returns)))


def _recovered_break(n: int = 260, seed: int = SEED) -> pd.Series:
    """Falls hard, then climbs back above where it started. A real break in the
    history with nothing left to act on."""
    rng = np.random.default_rng(seed)
    third = n // 3
    returns = np.concatenate(
        [
            rng.normal(0.0, 0.004, third),
            rng.normal(-0.012, 0.004, third),
            rng.normal(0.016, 0.004, n - 2 * third),
        ]
    )
    return pd.Series(100.0 * np.exp(np.cumsum(returns)))


def _random_walk(n: int = 260, seed: int = SEED) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(100.0 + np.cumsum(rng.normal(0, 1.0, n)))


# ===========================================================================
# the null - the only test that can catch a badly calibrated gate
# ===========================================================================


def test_a_random_walk_rarely_moves_a_verdict():
    """The headline risk. A gate that finds persistence in noise is worse than
    no gate: it launders a coin flip into a recommendation.

    Both estimators behind it were mis-calibrated when first written - Hurst
    called 53% of random walks trending, CUSUM false-alarmed on 59%. This is
    the test that would have caught either.
    """
    moved = 0
    trials = 40
    for offset in range(trials):
        view = health.read_persistence(_random_walk(seed=SEED + offset))
        verdict, _, _ = health.apply_persistence(
            Verdict.TRIM, "health 45 deteriorating", view, stop_breached=False
        )
        if verdict is not Verdict.TRIM:
            moved += 1

    assert moved / trials <= 0.15, f"{moved}/{trials} random walks changed the verdict"


def test_a_random_walk_is_not_a_re_entry():
    """Silence is not permission. With no evidence the dip reverts, adding to
    the position is a coin flip dressed up as a signal."""
    view = health.read_persistence(_random_walk())

    supported, blocker = health._add_is_supported(view)

    assert supported is False
    assert blocker and "no evidence" in blocker


# ===========================================================================
# refusal - too little data must not produce a confident answer
# ===========================================================================


def test_no_history_means_no_measurement():
    """`None`, not a default-filled view. Did-not-measure and measured-nothing
    are different findings and must not collapse into one object."""
    assert health.read_persistence(None) is None


def test_a_short_series_refuses_rather_than_guessing():
    assert health.read_persistence(pd.Series([100.0, 101.0, 99.0])) is None


def test_an_unmeasured_position_keeps_the_ungated_verdict():
    verdict, reason, view = health.apply_persistence(
        Verdict.EXIT, "health 30 below exit threshold", None, stop_breached=False
    )

    assert verdict is Verdict.EXIT
    assert view is None
    assert reason == "health 30 below exit threshold"


# ===========================================================================
# direction 1: hold through a dip
# ===========================================================================


def test_a_mean_reverting_fall_softens_the_sell():
    """What the whole gate exists for: the fall comes back, so do not dump."""
    view = health.read_persistence(_mean_reverting())
    assert view is not None and view.character == "mean_reverting", view

    verdict, reason, view = health.apply_persistence(
        Verdict.EXIT, "health 30 below exit threshold", view, stop_breached=False
    )

    assert verdict is Verdict.TRIM
    assert view.adjustment == "softened"
    assert "temporary" in reason


def test_softening_moves_one_step_not_all_the_way_to_hold():
    """A position at health 30 is in trouble whatever the series says. The gate
    reduces conviction; it does not reverse the finding."""
    view = health.read_persistence(_mean_reverting())

    verdict, _, _ = health.apply_persistence(
        Verdict.EXIT, "health 30", view, stop_breached=False
    )

    assert verdict is not Verdict.HOLD


def test_a_slow_reverter_is_not_softened():
    """Coming back within a year is not a reason to hold a losing swing
    position through the drawdown."""
    view = PersistenceView(character="mean_reverting", half_life=90.0)

    verdict, _, view = health.apply_persistence(
        Verdict.EXIT, "health 30", view, stop_breached=False
    )

    assert verdict is Verdict.EXIT
    assert view.adjustment is None


def test_a_broken_level_defeats_reversion():
    """Reverting to a mean that has itself moved down is not a recovery."""
    view = PersistenceView(character="mean_reverting", half_life=5.0, broke_down=True)

    verdict, _, view = health.apply_persistence(
        Verdict.EXIT, "health 30", view, stop_breached=False
    )

    assert verdict is Verdict.EXIT
    assert view.adjustment is None
    assert "lower mean" in (view.note or "")


# ===========================================================================
# direction 2: confirm a real decline
# ===========================================================================


def test_a_persistent_decline_escalates_the_sell():
    """The other half of the ask: down, and not coming back, means sell."""
    view = health.read_persistence(_persistent_decline())
    assert view is not None and view.broke_down, view
    view.character = "trending"

    verdict, reason, view = health.apply_persistence(
        Verdict.TRIM, "health 45 deteriorating", view, stop_breached=False
    )

    assert verdict is Verdict.EXIT
    assert view.adjustment == "escalated"
    assert "persistent" in reason


def test_a_recovered_break_is_not_a_live_problem():
    """A name that broke down in March and is back above that level by June has
    a real break in its history and nothing to act on today.

    The first version of this gate counted bars since detection instead, which
    measures when the fall *started* — not whether it is over. A decline that
    began four months ago and continues is precisely the case to sell, and the
    bar count disqualified it.
    """
    recovered = _recovered_break()

    view = health.read_persistence(recovered)

    assert view is not None
    assert view.recovered is True
    assert view.broke_down is False, "a healed break must not read as live"


def test_an_ongoing_decline_is_not_disqualified_by_its_age():
    """The failure the bar count caused: the longer a decline runs, the more
    certain it is, and the old rule ignored it precisely then."""
    view = health.read_persistence(_persistent_decline())

    assert view is not None
    assert view.broke_down is True
    assert view.bars_since_break is not None and view.bars_since_break > 30


# ===========================================================================
# the instruction the system does not get to overrule
# ===========================================================================


def test_a_breached_stop_is_never_softened():
    """The user chose that price. Quietly overriding it because a statistic
    disagrees is not a judgement this system is entitled to make."""
    view = health.read_persistence(_mean_reverting())

    verdict, _, _ = health.apply_persistence(
        Verdict.EXIT, "stop-loss breached at 900.00", view, stop_breached=True
    )

    assert verdict is Verdict.EXIT


def test_the_stop_survives_the_full_scorer():
    position = _position(stop_loss=95.0)
    ind = _indicators(90.0)

    result = health.score(position, ind, closes=_mean_reverting())

    assert result.verdict is Verdict.EXIT
    assert "stop-loss" in result.reason


# ===========================================================================
# end to end through score()
# ===========================================================================


def test_the_view_is_reported_so_the_verdict_is_auditable():
    result = health.score(_position(), _indicators(100.0), closes=_mean_reverting())

    assert result.persistence is not None
    assert result.persistence.character in {
        "trending",
        "mean_reverting",
        "random_walk",
        "unknown",
    }


def test_score_without_history_reports_no_persistence():
    result = health.score(_position(), _indicators(100.0))

    assert result.persistence is None


# ===========================================================================
# the buy side
# ===========================================================================


def test_add_still_fires_when_the_dip_demonstrably_reverts():
    """The gate must not simply switch ADD off - that would be a silent
    downgrade of the product, not a fix."""
    view = PersistenceView(character="mean_reverting", half_life=6.0)

    supported, blocker = health._add_is_supported(view)

    assert supported is True
    assert blocker is None


def test_add_is_blocked_after_a_downward_break():
    view = PersistenceView(character="mean_reverting", half_life=6.0, broke_down=True)

    supported, blocker = health._add_is_supported(view)

    assert supported is False
    assert blocker and "re-entry" in blocker


def test_unmeasured_add_keeps_the_previous_behaviour():
    """A position scored without history must not change verdict because of a
    feature that did not run."""
    supported, blocker = health._add_is_supported(None)

    assert supported is True
    assert blocker is None


@pytest.mark.parametrize("character", ["trending", "mean_reverting"])
def test_a_healthy_position_is_not_dragged_down_by_the_gate(character):
    """Escalation applies to TRIM and HOLD, but a HOLD with no break must stay
    a HOLD - otherwise the gate manufactures sells out of ordinary trends."""
    view = PersistenceView(character=character, half_life=5.0, broke_down=False)

    verdict, _, _ = health.apply_persistence(
        Verdict.HOLD, "health 75 - thesis intact", view, stop_breached=False
    )

    assert verdict is Verdict.HOLD
