"""preset.turnaround (QUERY_ROUTING §5.3, H17).

What can break and would matter: a company called a turnaround on one year of accounts (there is
nothing to have turned FROM); a missing statement or input read as a deterioration or as a
recovery; Altman's placeholder z=0.0 for an unmeasurable statement read as "deep distress" and
then "out of it"; the F-score boundary drifting; a price-break test that fires on noise, or that
cannot see a recovery; and a profile that finds signal in noise.
"""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pandas as pd
import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.algo import forensics as F
from alphadesk.algo import ic as ic_module
from alphadesk.algo import profiles as P
from alphadesk.algo import signals as sg
from alphadesk.algo import turnaround as TA
from alphadesk.services import query_reader as qr
from alphadesk.services import query_router as R

UNIVERSE = get_adapter("mock", 502).universe()

# Altman inputs for a company comfortably outside the distress zone (emerging Z'' ~ 6.5).
_HEALTHY = {"retained_earnings": 400.0, "ebit": 10.0, "total_liabilities": 400.0,
            "total_equity": 600.0}


def _st(ni, cfo, ltd, ca, cl, shares, gp, rev, ta=1000.0, **extra):
    return {"net_income": ni, "cash_flow_ops": cfo, "long_term_debt": ltd, "current_assets": ca,
            "current_liabilities": cl, "shares_outstanding": shares, "gross_profit": gp,
            "revenue": rev, "total_assets": ta, **_HEALTHY, **extra}


# The year before last: a normal year. Last year: a bad one against it (F = 1: only "cash above
# profit" holds, because the loss is bigger than the cash burn).
EARLIER = _st(50, 60, 200, 400, 200, 100, 300, 1000)
BAD = _st(-20, -10, 300, 300, 250, 110, 200, 900)


def test_the_f_score_boundary_up_two_passes_and_up_one_does_not():
    """§5.3 says F-score up >= 2. Two improvements on a bad year pass; one does not."""
    two = {**BAD, "shares_outstanding": 105, "long_term_debt": 290}    # no dilution, less leverage
    one = {**BAD, "shares_outstanding": 105}
    assert F.piotroski_delta(two, BAD, EARLIER) == 2
    assert F.piotroski_delta(one, BAD, EARLIER) == 1

    assert TA.turnaround_check(two, BAD, EARLIER).status == "pass"
    verdict = TA.turnaround_check(one, BAD, EARLIER)
    assert verdict.status == "fail"
    assert "F-score changed by +1 (needs +2)" in verdict.reasons
    assert "Altman Z was not in the distress zone last year" in verdict.reasons


def test_one_year_of_statements_is_never_a_turnaround():
    """The headline failure: nothing to compare, so nothing has turned. Not eligible, and the
    reason says what is missing - never assumed either way."""
    recovered = _st(40, 60, 250, 350, 200, 110, 270, 1000)
    for previous in (None, {}):
        verdict = TA.turnaround_check(recovered, previous, None)
        assert verdict.status == "insufficient"
        assert any("no last year's" in r for r in verdict.reasons)
        assert any("Altman Z cannot be compared" in r for r in verdict.reasons)
    feats = TA.turnaround_features(recovered, None, None, None)
    assert feats == {"piotroski_delta": None, "altman_delta": None, "upside_break": None}


def test_two_years_measure_the_altman_leg_but_the_f_score_change_needs_three():
    """An F-score for a year compares it with the year before, so a CHANGE in it needs three
    statements. Two give Altman but no F change, and the verdict says which test was missing."""
    distressed = {**BAD, "retained_earnings": -300.0, "ebit": -80.0, "total_liabilities": 900.0,
                  "total_equity": 100.0}
    recovered = _st(40, 60, 250, 350, 200, 110, 270, 1000)
    assert F.piotroski_delta(recovered, distressed, None) is None
    leaving, now, before = F.altman_leaving_distress(recovered, distressed)
    assert before.distressed and not now.distressed and leaving
    verdict = TA.turnaround_check(recovered, distressed, None)
    assert verdict.status == "pass" and "Altman Z out of the distress zone" in verdict.reasons[0]

    still = TA.turnaround_check(distressed, distressed, None)
    assert still.status == "insufficient"          # F change unmeasurable, Z measured and failing
    assert any("still in the distress zone" in r for r in still.reasons)


def test_an_unmeasurable_statement_is_none_not_a_zero_z():
    """`altman_z_score` returns z=0.0 when an input is missing. Read as a number, a statement
    with no EBIT would be 'deep distress' and next year's full one 'out of distress'."""
    no_ebit = {k: v for k, v in BAD.items() if k != "ebit"}
    assert F.altman_z_score(no_ebit).z == 0.0 and F.altman_z_score(no_ebit).missing
    assert F.altman_delta(EARLIER, no_ebit) is None
    assert F.altman_leaving_distress(EARLIER, no_ebit)[0] is None
    no_equity = {k: v for k, v in BAD.items() if k != "total_equity"}
    assert F.altman_delta(EARLIER, no_equity) is None       # the equity term would silently be 0


def test_an_input_missing_in_one_year_is_not_read_as_a_signal_lost():
    """This year's cash flow is missing: its two signals are left out of BOTH years' counts, so
    the change is 7 over the seven comparable signals, not 6 (a 'lost' signal that was never
    measured). Under six comparable signals the change is not given at all."""
    recovered = _st(40, 60, 250, 350, 200, 110, 270, 1000)
    assert F.piotroski_delta(recovered, BAD, EARLIER) == 8
    no_cash = {k: v for k, v in recovered.items() if k != "cash_flow_ops"}
    assert F.piotroski_delta(no_cash, BAD, EARLIER) == 7
    sparse = {k: v for k, v in recovered.items()
              if k not in ("cash_flow_ops", "current_assets", "shares_outstanding")}
    assert F.piotroski_delta(sparse, BAD, EARLIER) is None


# ------------------------------------------------------------------ the upward price break


def test_the_null_the_upward_break_rarely_fires_on_a_random_walk():
    """Page's CUSUM at the threshold calibrated for `downside_break` (2.8% false alarms at 260 and
    400 bars); mirrored, the same null holds. Bound: that rate plus four binomial standard errors.
    Measured: 2.5% at 250 bars, 3.2% at 400."""
    for n in (250, 400):
        rng = np.random.default_rng(606 + n)
        trials = 600
        fired = sum(TA.upside_break_flag(pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))))
                    == 1.0 for _ in range(trials))
        base = 0.028
        assert fired / trials < base + 4 * math.sqrt(base * (1 - base) / trials), (n, fired)


def test_a_fall_then_recovery_is_an_upward_break_and_cusum_break_cannot_see_it():
    """Why the profile does not use `signals.cusum_break`, which the design names: on a V it calls
    'upward' about one time in ten. The mirrored downside detector finds most of them."""
    found = cusum_up = 0
    for seed in range(120):
        rng = np.random.default_rng(5000 + seed)
        steps = np.concatenate([rng.normal(-0.004, 0.015, 200), rng.normal(0.004, 0.015, 200)])
        close = pd.Series(100 * np.exp(np.cumsum(steps)))
        found += TA.upside_break_flag(close) == 1.0
        cb = sg.cusum_break(close)
        cusum_up += bool(cb["detected"] and cb["direction"] == "upward")
    assert found / 120 >= 0.75
    assert cusum_up / 120 < 0.25


def test_too_short_a_history_for_the_break_test_is_none():
    assert TA.upside_break_flag(pd.Series(np.linspace(100, 110, 40))) is None
    assert TA.upside_break_flag(None) is None


# ------------------------------------------------------------------------ the profile


def test_the_profile_is_the_declared_one_on_its_own_sleeves():
    profile = P.PRESET_PROFILES["preset.turnaround"]
    assert profile.weights == {"f_score": 0.35, "z_score": 0.25, "break": 0.20, "momentum": 0.20}
    assert profile.sleeve_spec["break"] == {"upside_break": 1.0}
    assert all(f in P.FEATURES for spec in profile.sleeve_spec.values() for f in spec)


def test_the_null_the_turnaround_profile_finds_no_signal_in_noise():
    """Random features and random forward returns: mean rank IC ~0, ~5% of trials 'significant'."""
    profile = P.PRESET_PROFILES["preset.turnaround"]
    rng = np.random.default_rng(29)
    ics, hits, trials, n = [], 0, 150, 45
    for _ in range(trials):
        raw = {f"S{i:02d}": {"piotroski_delta": float(rng.integers(-4, 5)),
                             "altman_delta": float(rng.normal()),
                             "upside_break": float(rng.random() < 0.1),
                             "rel_strength": float(rng.normal())} for i in range(n)}
        res = P.score_profile(profile, raw, {s: "X" for s in raw},
                              lambda s: profile.sleeve_spec, features=P.FEATURES)
        ic = ic_module.information_coefficient(
            np.array([res.scores[s].score for s in sorted(raw)]), rng.normal(size=n))
        ics.append(ic)
        t = ic * np.sqrt((n - 2) / (1 - ic * ic))
        hits += ic_module.t_two_sided_p(float(t), n - 2) < 0.05
    assert abs(np.mean(ics)) < 4.5 / np.sqrt(n - 1) / np.sqrt(trials)
    assert hits / trials < 0.12


@pytest.mark.parametrize("text", ["turnaround stocks", "recovery plays in metals",
                                  "comeback stories"])
def test_the_words_read_as_the_preset_and_route_to_its_profile(text):
    reading = asyncio.run(qr.read_query(text, UNIVERSE, llm_factory=None, tag_vocabulary=[]))
    p = R.route(reading.plan, R.DataAvailability(frozenset({"sector"})))
    assert p.preset == "preset.turnaround" and p.ranked_for == "turnaround profile"
    assert p.eligibility == ("turnaround.piotroski_delta", "turnaround.altman_exit")
    assert any("one-off" in q for q in p.research_questions)
