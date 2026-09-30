"""preset.turnaround: companies whose accounts have turned (QUERY_ROUTING §5.3, H17).

**Eligibility** (checked on measured facts, before ranking):

* the Piotroski F-score rose by at least `F_DELTA_MIN` year on year (`forensics.piotroski_delta`),
  which needs THREE annual statements, because the F-score of a year compares it with the year
  before; or
* the Altman Z moved out of the distress zone between last year's statement and this year's
  (`forensics.altman_leaving_distress`), which needs two.

A company whose statements do not allow either test is excluded as "cannot be checked", never
assumed to have turned. One year of statements is never enough.

**Profile** (declared prior, §5.3): piotroski_delta 0.35 · altman_delta 0.25 · an upward level
break in the price 0.20 · momentum 0.20. The break is `signals.upside_break` (Page's CUSUM against
an earlier baseline, the mirror of `downside_break`), not `signals.cusum_break`, whose pooled mean
calls a fall-then-recovery a break in either direction about equally often. Momentum is the
63-day relative strength only: distance from the 52-week high measures the old fall, not the
recovery.
"""

from __future__ import annotations

from typing import Mapping

import pandas as pd

from alphadesk.algo import forensics
from alphadesk.algo import profiles as P
from alphadesk.algo import signals
from alphadesk.algo.presets import EligibilityVerdict

# §5.3: "F-score up >= 2 year on year". A policy bound, not fitted.
F_DELTA_MIN = 2

TURNAROUND = P.Profile(
    "preset.turnaround",
    {"f_score": 0.35, "z_score": 0.25, "break": 0.20, "momentum": 0.20},
    source="declared prior, QUERY_ROUTING §5.3: a turnaround is judged on improving accounts "
           "first (F-score and Altman Z changes), then on the price confirming it; not fitted "
           "to any data",
    sleeve_spec={
        "f_score": {"piotroski_delta": 1.0},
        "z_score": {"altman_delta": 1.0},
        "break": {"upside_break": 1.0},
        "momentum": {"rel_strength": 1.0},
    })
P.PRESET_PROFILES[TURNAROUND.id] = TURNAROUND

P.FEATURES.update({f.id: f for f in (
    P.Feature("piotroski_delta", True, "needs three annual statements"),
    P.Feature("altman_delta", True, "needs this year's and last year's statements"),
    P.Feature("upside_break", True),
)})


def upside_break_flag(close: pd.Series | None) -> float | None:
    """1.0 if the price level broke upward against its earlier baseline, 0.0 if it was tested and
    did not, None if the history is too short to test."""
    if close is None:
        return None
    out = signals.upside_break(close)
    if out.get("reason"):
        return None
    return 1.0 if out["detected"] else 0.0


def turnaround_features(current: Mapping | None, previous: Mapping | None,
                        earlier: Mapping | None, close: pd.Series | None) -> dict[str, float | None]:
    f_delta = forensics.piotroski_delta(_d(current), _d(previous), _d(earlier))
    return {
        "piotroski_delta": None if f_delta is None else float(f_delta),
        "altman_delta": forensics.altman_delta(_d(current), _d(previous)),
        "upside_break": upside_break_flag(close),
    }


def _d(statement: Mapping | None) -> dict | None:
    return dict(statement) if statement else None


def turnaround_check(current: Mapping | None, previous: Mapping | None,
                     earlier: Mapping | None) -> EligibilityVerdict:
    """pass if either test is measured and met; fail if both are measured and neither is met;
    insufficient if neither is met and at least one could not be measured."""
    f_delta = forensics.piotroski_delta(_d(current), _d(previous), _d(earlier))
    leaving, z_now, z_before = forensics.altman_leaving_distress(_d(current), _d(previous))

    met: list[str] = []
    if f_delta is not None and f_delta >= F_DELTA_MIN:
        met.append(f"Piotroski F-score up {f_delta} year on year")
    if leaving:
        met.append(f"Altman Z out of the distress zone ({z_before.z:.2f} -> {z_now.z:.2f})")
    if met:
        return EligibilityVerdict("pass", met)

    failed: list[str] = []
    unverifiable: list[str] = []
    if f_delta is None:
        missing = [name for name, st in (("this year's", current), ("last year's", previous),
                                         ("the year before's", earlier)) if not st]
        unverifiable.append(
            "F-score change cannot be measured: " + (
                "no " + ", ".join(missing) + " statement" if missing
                else "too few comparable inputs in the statements"))
    else:
        failed.append(f"F-score changed by {f_delta:+d} (needs +{F_DELTA_MIN})")
    if leaving is None:
        unverifiable.append("Altman Z cannot be compared: needs complete statements for this "
                            "year and last year")
    elif z_before is not None and z_before.distressed:
        failed.append(f"Altman Z is still in the distress zone ({z_now.z:.2f})")
    else:
        failed.append("Altman Z was not in the distress zone last year")
    if unverifiable:
        return EligibilityVerdict("insufficient", unverifiable + failed)
    return EligibilityVerdict("fail", failed)
