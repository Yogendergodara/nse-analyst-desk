"""Size-band profiles and gates (QUERY_ROUTING §5.7.1, H5b).

A size band asked for on its own ("top 10 mid tier companies") selects that band's profile: the
weights that band should be judged by, and the safety gate a name in that band must clear.

The weights are DECLARED PRIORS. The literature shows the emphasis (quality matters more among
small caps - Asness, Frazzini, Israel, Moskowitz & Pedersen 2018, "Size Matters, If You Control
Your Junk"); it does not supply the numbers, and none was tuned to any data. Stage 6 measures
whether each profile predicts anything.

The gate thresholds are policy bounds with a stated reason, not fitted values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from alphadesk.algo import qmj
from alphadesk.algo.profiles import Profile

_SOURCE = ("declared prior, QUERY_ROUTING §5.7.1; emphasis after Asness et al. 2018 "
           "(quality matters most among small caps); weights are not fitted")
# "If you control your junk": the small-cap quality sleeve is quality-minus-junk (H23), outside
# banks and holding companies, whose own quality measures stay.
_QMJ = {"sleeve_overrides": {"quality": qmj.QMJ_SLEEVE}, "override_exempt": qmj.EXEMPT_GROUPS}

SIZE_PROFILES: dict[str, Profile] = {
    "large": Profile("size.large", {"quality": 0.30, "momentum": 0.25, "value": 0.20,
                                    "low_vol": 0.15, "growth": 0.10}, source=_SOURCE),
    "mid": Profile("size.mid", {"growth": 0.30, "quality": 0.30, "momentum": 0.20,
                                "value": 0.10, "low_vol": 0.10}, source=_SOURCE),
    "small": Profile("size.small", {"quality": 0.40, "growth": 0.25, "value": 0.15,
                                    "momentum": 0.15, "low_vol": 0.05}, source=_SOURCE, **_QMJ),
}

# Amihud illiquidity percentile ceilings, on a 0-100 scale where 100 is the MOST illiquid name in the
# set. A mid cap in the worst 30%, or a small cap in the worst half, is too hard to trade to be shown
# as a recommendation. (`signals.illiquidity_percentile` returns 0-1 and returns 0.5 for a name it
# could not measure; the caller must scale it and must not pass that invented 0.5 in.)
ILLIQUIDITY_MAX = {"large": None, "mid": 70.0, "small": 50.0}
# Promoter pledge above this share of the promoter holding is a solvency warning by itself.
PLEDGE_MAX_SMALL = 25.0


@dataclass
class GateVerdict:
    status: str                                   # pass | insufficient | avoid
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def size_gate(band: str, facts: Mapping[str, float | None]) -> GateVerdict:
    """The extra gate for a size band. Unknown inputs are `insufficient`, never a pass."""
    if band not in SIZE_PROFILES:
        raise KeyError(band)
    verdict = GateVerdict("pass")
    ceiling = ILLIQUIDITY_MAX[band]

    if ceiling is not None:
        pct = facts.get("illiquidity_percentile")
        if pct is None:
            verdict.status = "insufficient"
            verdict.reasons.append(
                f"liquidity could not be measured, and a {band} cap must be liquid enough to trade")
        elif pct > ceiling:
            verdict.status = "avoid"
            verdict.reasons.append(
                f"too illiquid for a {band} cap: in the {pct:.0f}th illiquidity percentile "
                f"(limit {ceiling:.0f})")

    if band == "small":
        # The junk gate: both accounting screens must be MEASURABLE. Unmeasured is not clean.
        unmeasured = [name for name, key in (("Beneish", "beneish_m"), ("Altman", "altman_z"))
                      if facts.get(key) is None]
        if unmeasured and verdict.status != "avoid":
            verdict.status = "insufficient"
            verdict.reasons.append(
                " and ".join(unmeasured) + " could not be computed: a small cap whose books "
                "cannot be checked is not shown as safe")
        pledge = facts.get("promoter_pledge")
        if pledge is None:
            verdict.flags.append("promoter pledge not disclosed (not treated as zero)")
        elif pledge > PLEDGE_MAX_SMALL:
            verdict.status = "avoid"
            verdict.reasons.insert(0, f"promoter pledge {pledge:.0f}% of holding exceeds "
                                      f"{PLEDGE_MAX_SMALL:.0f}%")
    return verdict
