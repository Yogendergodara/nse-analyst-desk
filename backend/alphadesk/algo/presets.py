"""Presets: named groups of eligibility rules and a scoring profile (QUERY_ROUTING §5.3).

A preset is a rule about WHO may appear (eligibility, checked on measured facts) and a profile that
orders those who do. This module holds `preset.beginner` (H8). Later presets (dividend, startup,
turnaround) register the same way.

The two ways a name fails a rule are kept apart on purpose:

* `fail`         - it was measured and does not meet the rule (volatility above the median).
* `insufficient` - the input could not be measured, so the rule cannot be checked. A name we cannot
                   check is never shown as safe; it is excluded, with that reason.

The thresholds are policy bounds with a stated reason, not fitted values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from alphadesk.algo import qmj
from alphadesk.algo.profiles import PRESET_PROFILES, Profile

BEGINNER = Profile(
    "preset.beginner",
    {"quality": 0.40, "low_vol": 0.35, "value": 0.15, "momentum": 0.10},
    source="declared prior, QUERY_ROUTING §5.3: a first-time investor is served by quality and low "
           "volatility first; not fitted to any data. Quality is quality-minus-junk (Asness, "
           "Frazzini & Pedersen 2019), except for banks and holding companies",
    sleeve_overrides={"quality": qmj.QMJ_SLEEVE}, override_exempt=qmj.EXEMPT_GROUPS)
PRESET_PROFILES[BEGINNER.id] = BEGINNER

# A beginner-safe name is no more volatile than the typical name in the set it was chosen from...
VOL_MAX_PERCENTILE = 50.0          # i.e. at or below the median forecast volatility
# ...trades easily (the illiquid half of the set is out)...
ILLIQUIDITY_MAX = 50.0
# ...and does not amplify the market by much. 1.2 is a policy bound: a stock that moves 20% more than
# the index is still a beginner's stock; one that moves 50% more is not.
BETA_MAX = 1.2


@dataclass
class EligibilityVerdict:
    status: str                                   # pass | fail | insufficient
    reasons: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)   # which rule each reason comes from


# Gate outcomes that REMOVE a name from a beginner list instead of labelling it (NEXT_FIXES P-5:
# "Starter returns only names that pass every safety filter"). Under any other preset these names
# stay in place marked AVOID / WATCH / INSUFFICIENT_DATA, as before. `conviction` is deliberately not
# here: a WATCH below the conviction floor is the algorithm's score, not a failed safety check.
SAFETY_GATES_FAILED = {
    "hard_veto": "accounting / hard veto",
    "risk_reward": "risk-reward below the floor",
    "kill_switch": "portfolio kill switch",
}
SAFETY_GATES_UNCHECKED = {
    "data_readiness": "data not ready, so the checks could not run",
    "size_gate": "size band could not be checked",
}


def safety_gate(blocked_by: str | None) -> tuple[str, str] | None:
    """(kind, rule label) when a gate's outcome removes a name from a beginner list, else None.
    kind: 'failed' (a check ran and said no) or 'could_not_check'."""
    if blocked_by in SAFETY_GATES_FAILED:
        return "failed", SAFETY_GATES_FAILED[blocked_by]
    if blocked_by in SAFETY_GATES_UNCHECKED:
        return "could_not_check", SAFETY_GATES_UNCHECKED[blocked_by]
    return None


def beginner_check(facts: Mapping[str, object]) -> EligibilityVerdict:
    """The beginner eligibility rules on one name's measured facts.

    facts: forecast_vol, vol_median, illiquidity_percentile (0-100, 100 = least liquid), beta,
    altman_measured (bool), altman_distressed (bool), beneish_measured (bool), beneish_m (float).
    A missing (None) input makes the rule unverifiable, which is `insufficient`, never a pass. The
    Altman and Beneish cut-offs are the published ones in algo/forensics.py; none is tuned here.
    """
    from alphadesk.algo.forensics import BENEISH_THRESHOLD

    failed: list[str] = []
    unverifiable: list[str] = []
    failed_rules: list[str] = []
    unverifiable_rules: list[str] = []

    def fail(rule: str, why: str) -> None:
        failed.append(why)
        failed_rules.append(rule)

    def unknown(rule: str, why: str) -> None:
        unverifiable.append(why)
        unverifiable_rules.append(rule)

    vol, median = facts.get("forecast_vol"), facts.get("vol_median")
    if vol is None or median is None:
        unknown("volatility", "volatility could not be measured")
    elif vol > median:
        fail("volatility", f"volatility {vol:.0f}% is above the set's median of {median:.0f}%")

    pct = facts.get("illiquidity_percentile")
    if pct is None:
        unknown("liquidity", "liquidity could not be measured")
    elif pct > ILLIQUIDITY_MAX:
        fail("liquidity", f"too illiquid: in the {pct:.0f}th illiquidity percentile "
                          f"(limit {ILLIQUIDITY_MAX:.0f})")

    if not facts.get("altman_measured"):
        unknown("altman", "could not check Altman Z: it could not be computed, so distress "
                          "cannot be ruled out")
    elif facts.get("altman_distressed"):
        fail("altman", "Altman Z is in the distress zone")

    # Beneish M-Score: an earnings-manipulation screen needing two years of statements. Not
    # computable is "could not check", never "clean" - a missing score is not an M of 0.
    m = facts.get("beneish_m")
    if not facts.get("beneish_measured") or m is None:
        unknown("beneish", "could not check Beneish M-Score: two years of statements are needed "
                           "and were not available")
    elif float(m) > BENEISH_THRESHOLD:
        fail("beneish", f"Beneish M-Score {float(m):.2f} is above {BENEISH_THRESHOLD} "
                        "(earnings-manipulation flag)")

    beta = facts.get("beta")
    if beta is None:
        unknown("beta", "beta could not be measured")
    elif beta > BETA_MAX:
        fail("beta", f"beta {beta:.2f} is above {BETA_MAX}")

    if failed:
        return EligibilityVerdict("fail", failed, failed_rules)
    if unverifiable:
        return EligibilityVerdict("insufficient", unverifiable, unverifiable_rules)
    return EligibilityVerdict("pass")
