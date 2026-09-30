"""Did research help? (NEXT_FIXES P-9, stage 5.)

Every research verdict is stored with the algorithm's rank at the time. Once a verdict's
horizon has passed, the forward return of the names research let through (approve, flag)
can be compared with the ones it rejected. If rejected names did no worse, research is
removing good stocks and replacing them with worse ones, and that is worth knowing.

This is one comparison, uncorrected, on whatever few verdicts exist; it says "cannot tell"
until both groups reach `MIN_GROUP`. It is a measurement, not a verdict on the model.

Stage 6 (QUERY_ROUTING §5b rule 12, H19) rides on the same stored rows: each verdict row carries
the profile that ordered its list and the unrounded profile score, so `profile_ic` reports each
profile's rank IC against the matured forward return, Benjamini-Hochberg corrected across every
profile x horizon together (`algo.ic.profile_ic`). That measures the ALGORITHM's ordering, so
every scored row counts whatever research then decided about it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import statistics
from datetime import datetime, timedelta, timezone

from alphadesk.algo import ic as ic_mod

log = logging.getLogger(__name__)

MIN_GROUP = 30
HORIZON_SESSIONS = 21
NOTE = (
    "One comparison, uncorrected for multiple testing, and only as good as the number of "
    "matured verdicts behind it. A difference within about two standard errors is not evidence "
    "either way."
)
IC_NOTE = (
    "Rank IC of each profile's score against the forward return, Benjamini-Hochberg corrected "
    "across all profile x horizon tests together. A period is one forward window: lists decided "
    "within a day are averaged into one period and lists whose windows overlap an earlier one are "
    "skipped, so the t-statistic counts independent periods, never names. Only researched names "
    "are stored, so this is the IC within the top of each list, not across the whole universe. "
    "A negative IC that survives is 'inverted': the profile orders names backwards. A profile is "
    "reported as measured, not re-tuned until it looks good."
)


def _mature_after(sessions: int) -> timedelta:
    """Calendar days after which `sessions` trading days have certainly passed."""
    return timedelta(days=math.ceil(sessions * 7 / 5))


def _when(value) -> datetime:
    if not isinstance(value, datetime):
        value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _forward_return(adapter, symbol: str, decided: datetime, sessions: int,
                    frames: dict | None = None) -> float | None:
    """Close at `sessions` bars after the decision, over the close the algorithm saw.

    `frames` caches each symbol's history for one report, so several horizons and rows of the
    same name cost one fetch.
    """
    if frames is not None and symbol in frames:
        frame = frames[symbol]
    else:
        frame = adapter.history(symbol, 500)
        if frames is not None:
            frames[symbol] = frame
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


async def _profile_ic(rows: list[dict], adapter, now: datetime, horizons: tuple[int, ...],
                      frames: dict) -> dict:
    """Stage 6: each profile's rank IC per horizon, BH-corrected across all of them together.

    Only rows whose list was ORDERED by a profile count: a row with no profile id or no profile
    score (the default ranker order, or written before migration 012) has no score to test and
    is counted as `unscored_rows`, never as a score of 0. Cached and 'unavailable' research rows
    still count - the score was computed for that request whatever research did.
    """
    observations: list[dict] = []
    seen: set[tuple[str, str]] = set()
    unscored = 0
    for row in rows:
        key = (row["request_id"], row["symbol"])
        if key in seen:
            continue
        seen.add(key)
        if row.get("profile_id") is None or row.get("profile_score") is None:
            unscored += 1
            continue
        decided = _when(row["decided_at"])
        for horizon in horizons:
            forward = None
            if now >= decided + _mature_after(horizon):
                try:
                    forward = await asyncio.to_thread(
                        _forward_return, adapter, row["symbol"], decided, horizon, frames)
                except Exception as exc:
                    log.warning("no forward return for %s: %s", row["symbol"], exc)
            observations.append({
                "profile": row["profile_id"], "horizon": horizon,
                "cross_section": row["request_id"], "decided": decided, "symbol": row["symbol"],
                "score": float(row["profile_score"]), "forward": forward,
            })

    result = ic_mod.profile_ic(
        observations, window_days={h: _mature_after(h).days for h in horizons})
    result.update(horizons=list(horizons), unscored_rows=unscored, note=IC_NOTE)
    if not result["tests"]:
        result["reason"] = "no stored verdict came from a list ordered by a scoring profile yet"
    elif not result["measured"]:
        result["reason"] = (f"cannot tell yet: no profile has {ic_mod.MIN_PERIODS} non-overlapping "
                            "periods of matured outcomes")
    else:
        result["reason"] = ""
    return result


async def research_effect_report(
    store, adapter, now: datetime | None = None, horizon_sessions: int = HORIZON_SESSIONS,
    min_group: int = MIN_GROUP, ic_horizons: tuple[int, ...] | None = None,
) -> dict:
    now = now or datetime.now(timezone.utc)
    rows = await store.get_research_verdicts()
    frames: dict = {}
    out = {
        "measured": False, "horizon_sessions": horizon_sessions, "min_group": min_group,
        "groups": {"passed": _summary([]), "rejected": _summary([])},
        "difference_pct": None, "standard_error": None, "pending": 0, "unavailable": 0,
        "reason": "", "note": NOTE,
        # The IC is measured at the horizon this report already matures outcomes at, unless a
        # caller asks for more; every horizon asked for joins the one BH family.
        "profile_ic": await _profile_ic(
            rows, adapter, now, tuple(ic_horizons or (horizon_sessions,)), frames),
    }
    if not rows:
        out["reason"] = "no research verdicts have been recorded yet"
        return out

    mature_after = _mature_after(horizon_sessions)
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
                _forward_return, adapter, row["symbol"], decided, horizon_sessions, frames)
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
