"""Did research help? (NEXT_FIXES P-9, stage 5.)

Every research verdict is stored with the algorithm's rank at the time. Once a verdict's
horizon has passed, the forward return of the names research let through (approve, flag)
can be compared with the ones it rejected. If rejected names did no worse, research is
removing good stocks and replacing them with worse ones, and that is worth knowing.

This is one comparison, uncorrected, on whatever few verdicts exist; it says "cannot tell"
until both groups reach `MIN_GROUP`. It is a measurement, not a verdict on the model.
"""

from __future__ import annotations

import asyncio
import logging
import math
import statistics
from datetime import datetime, timedelta, timezone

log = logging.getLogger(__name__)

MIN_GROUP = 30
HORIZON_SESSIONS = 21
NOTE = (
    "One comparison, uncorrected for multiple testing, and only as good as the number of "
    "matured verdicts behind it. A difference within about two standard errors is not evidence "
    "either way."
)


def _when(value) -> datetime:
    if not isinstance(value, datetime):
        value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _forward_return(adapter, symbol: str, decided: datetime, sessions: int) -> float | None:
    """Close at `sessions` bars after the decision, over the close the algorithm saw."""
    frame = adapter.history(symbol, 500)
    if frame is None or frame.empty:
        return None
    index = frame.index
    if getattr(index, "tz", None) is None:
        index = index.tz_localize("UTC")
    before = [i for i, ts in enumerate(index) if ts.to_pydatetime() <= decided]
    if not before:
        return None
    start = before[-1]
    if start + sessions >= len(frame):
        return None
    entry, exit_ = float(frame["close"].iloc[start]), float(frame["close"].iloc[start + sessions])
    return None if entry <= 0 else (exit_ / entry - 1) * 100


def _summary(returns: list[float]) -> dict:
    if not returns:
        return {"n": 0, "mean_pct": None, "median_pct": None, "hit_rate": None}
    return {
        "n": len(returns), "mean_pct": round(sum(returns) / len(returns), 3),
        "median_pct": round(statistics.median(returns), 3),
        "hit_rate": round(sum(1 for r in returns if r > 0) / len(returns), 3),
    }


async def research_effect_report(
    store, adapter, now: datetime | None = None, horizon_sessions: int = HORIZON_SESSIONS,
    min_group: int = MIN_GROUP,
) -> dict:
    now = now or datetime.now(timezone.utc)
    rows = await store.get_research_verdicts()
    out = {
        "measured": False, "horizon_sessions": horizon_sessions, "min_group": min_group,
        "groups": {"passed": _summary([]), "rejected": _summary([])},
        "difference_pct": None, "standard_error": None, "pending": 0, "unavailable": 0,
        "reason": "", "note": NOTE,
    }
    if not rows:
        out["reason"] = "no research verdicts have been recorded yet"
        return out

    mature_after = timedelta(days=math.ceil(horizon_sessions * 7 / 5))
    seen: set[tuple[str, str]] = set()
    passed: list[float] = []
    rejected: list[float] = []

    for row in rows:
        if row["verdict"] == "unavailable":
            out["unavailable"] += 1
            continue
        if row.get("cached"):
            continue                      # the same judgement replayed, not a new one
        key = (row["request_id"], row["symbol"])
        if key in seen:
            continue
        seen.add(key)

        decided = _when(row["decided_at"])
        if now < decided + mature_after:
            out["pending"] += 1
            continue
        try:
            forward = await asyncio.to_thread(
                _forward_return, adapter, row["symbol"], decided, horizon_sessions)
        except Exception as exc:
            log.warning("no forward return for %s: %s", row["symbol"], exc)
            forward = None
        if forward is None:
            out["pending"] += 1
            continue
        (rejected if row["verdict"] == "reject" else passed).append(forward)

    out["groups"] = {"passed": _summary(passed), "rejected": _summary(rejected)}
    if len(passed) < min_group or len(rejected) < min_group:
        out["reason"] = (
            f"cannot tell yet: {len(passed)} passed and {len(rejected)} rejected names have "
            f"matured, and each group needs {min_group}"
        )
        return out

    mean_p, mean_r = sum(passed) / len(passed), sum(rejected) / len(rejected)
    se = math.sqrt(statistics.variance(passed) / len(passed)
                   + statistics.variance(rejected) / len(rejected))
    out.update(measured=True, difference_pct=round(mean_p - mean_r, 4),
               standard_error=round(se, 4), reason="")
    return out
