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


def beginner_check(facts: Mapping[str, object]) -> EligibilityVerdict:
    """The beginner eligibility rules on one name's measured facts.

    facts: forecast_vol, vol_median, illiquidity_percentile (0-100, 100 = least liquid), beta,
    altman_measured (bool), altman_distressed (bool). A missing (None) input makes the rule
    unverifiable, which is `insufficient`, never a pass.
    """
    failed: list[str] = []
    unverifiable: list[str] = []

    vol, median = facts.get("forecast_vol"), facts.get("vol_median")
    if vol is None or median is None:
        unverifiable.append("volatility could not be measured")
    elif vol > median:
        failed.append(f"volatility {vol:.0f}% is above the set's median of {median:.0f}%")

    pct = facts.get("illiquidity_percentile")
    if pct is None:
        unverifiable.append("liquidity could not be measured")
    elif pct > ILLIQUIDITY_MAX:
        failed.append(f"too illiquid: in the {pct:.0f}th illiquidity percentile "
                      f"(limit {ILLIQUIDITY_MAX:.0f})")

    if not facts.get("altman_measured"):
        unverifiable.append("Altman Z could not be computed, so distress cannot be ruled out")
    elif facts.get("altman_distressed"):
        failed.append("Altman Z is in the distress zone")

    beta = facts.get("beta")
    if beta is None:
        unverifiable.append("beta could not be measured")
    elif beta > BETA_MAX:
        failed.append(f"beta {beta:.2f} is above {BETA_MAX}")

    if failed:
        return EligibilityVerdict("fail", failed)
    if unverifiable:
        return EligibilityVerdict("insufficient", unverifiable)
    return EligibilityVerdict("pass")
