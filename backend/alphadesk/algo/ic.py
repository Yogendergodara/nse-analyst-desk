"""Information Coefficient — the measurement layer (ALGORITHMS.md, IC framework).

Everything else in `algo/` proposes an answer. This module is how you find out
whether any of it is better than chance.

The IC is the cross-sectional correlation between a factor's value today and
the return that followed. It is the number desks use to separate a real signal
from a story, and it has one property that makes it the right thing to build
first here: it needs no model, no training set and no promotion ladder. It is
arithmetic on data we already have.

Three decisions worth stating, because each is a place this is usually got
wrong:

**Rank IC by default.** Pearson IC on raw factor values is dominated by the
tails — one stock that doubles can carry the entire correlation. Spearman on
ranks measures what the strategy actually does, which is *order* names.

**The t-statistic uses the number of periods, not the number of stocks.**
Five hundred stocks in one month is one observation of the factor, not five
hundred. Treating breadth as sample size is the single most common way a dead
factor is reported as significant.

**Multiple testing is corrected.** Testing twelve factors and reporting the
best one at p < 0.05 finds a "significant" factor in pure noise about half the
time. Benjamini-Hochberg is applied across every factor tested together.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Below this many names a cross-sectional correlation is noise. Six is already
# generous - it is the point where a single stock stops being able to set the
# sign of the whole period.
MIN_BREADTH = 6

# Below this many periods an ICIR is not interpretable, whatever it says.
MIN_PERIODS = 12

# What the literature considers meaningful for equity factors. Quoted so the
# thresholds in the code are not mistaken for something we derived.
IC_WEAK = 0.02
IC_DECENT = 0.03
IC_STRONG = 0.05


# ===========================================================================
# distributions, without scipy
# ===========================================================================


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _betacf(a: float, b: float, x: float, iterations: int = 200) -> float:
    """Continued fraction for the incomplete beta (Lentz's method)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d

    for m in range(1, iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value for Student's t.

    The normal approximation would do at 200 periods and is meaningfully wrong
    at 20 - which is the range an honest backtest of this system actually has.
    """
    if df <= 0 or not math.isfinite(t):
        return 1.0
    return float(np.clip(_incomplete_beta(df / 2.0, 0.5, df / (df + t * t)), 0.0, 1.0))


def benjamini_hochberg(p_values: list[float], fdr: float = 0.10) -> list[bool]:
    """Which hypotheses survive at a false-discovery rate of `fdr`.

    Testing twelve factors and reporting the best at p < 0.05 finds something
    "significant" in pure noise roughly half the time. This controls the share
    of claimed discoveries that are false, which is the quantity anyone reading
    a factor table actually cares about.
    """
    n = len(p_values)
    if n == 0:
        return []

    order = sorted(range(n), key=lambda i: p_values[i])
    passed = [False] * n
    cutoff_rank = 0

    for rank, index in enumerate(order, start=1):
        if p_values[index] <= fdr * rank / n:
            cutoff_rank = rank

    for rank, index in enumerate(order, start=1):
        if rank <= cutoff_rank:
            passed[index] = True
    return passed


# ===========================================================================
# a single period
# ===========================================================================


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, so ties do not create artificial ordering."""
    order = values.argsort()
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)

    # average the ranks within each tied group
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(unique) < len(values):
        sums = np.zeros(len(unique))
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return ranks


def information_coefficient(
    factor: np.ndarray | pd.Series,
    forward_returns: np.ndarray | pd.Series,
    method: str = "rank",
) -> float:
    """Correlation between a factor today and the return that followed.

    `nan` when there is nothing to measure - never 0.0, which would read as
    "measured, and found no signal" rather than "did not measure".
    """
    x = np.asarray(factor, dtype=float)
    y = np.asarray(forward_returns, dtype=float)
    if len(x) != len(y):
        raise ValueError("factor and forward returns must be the same length")

    usable = np.isfinite(x) & np.isfinite(y)
    x, y = x[usable], y[usable]
    if len(x) < MIN_BREADTH:
        return float("nan")

    if method == "rank":
        x, y = _rank(x), _rank(y)

    if x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")          # a constant factor has no ordering to test

    return float(np.corrcoef(x, y)[0, 1])


# ===========================================================================
# across periods
# ===========================================================================


@dataclass
class ICReport:
    """What one factor did, over time."""

    factor: str
    n_periods: int
    mean_ic: float
    ic_std: float
    icir: float
    t_stat: float
    p_value: float
    hit_rate: float                       # share of periods with IC > 0
    mean_breadth: float
    horizon_days: int
    method: str = "rank"
    survives_fdr: bool | None = None      # set by `evaluate_factors`
    per_period: list[float] = field(default_factory=list)

    @property
    def interpretable(self) -> bool:
        """Enough periods for the ICIR to mean anything."""
        return self.n_periods >= MIN_PERIODS

    @property
    def strength(self) -> str:
        magnitude = abs(self.mean_ic)
        if not self.interpretable:
            return "not measurable yet"
        if magnitude >= IC_STRONG:
            return "strong"
        if magnitude >= IC_DECENT:
            return "decent"
        if magnitude >= IC_WEAK:
            return "weak"
        return "none"

    @property
    def verdict(self) -> str:
        """One sentence an analyst can act on."""
        if not self.interpretable:
            return (
                f"{self.n_periods} periods measured, {MIN_PERIODS} needed before an "
                "ICIR means anything - this is not yet evidence either way"
            )
        if self.survives_fdr is False:
            return (
                f"IC {self.mean_ic:+.4f} (t={self.t_stat:+.2f}) does not survive "
                "correction for the number of factors tested - treat as noise"
            )
        if self.p_value > 0.05:
            return (
                f"IC {self.mean_ic:+.4f} is indistinguishable from zero "
                f"(t={self.t_stat:+.2f}, p={self.p_value:.3f})"
            )
        direction = "predictive" if self.mean_ic > 0 else "inverted - the sign is backwards"
        return (
            f"IC {self.mean_ic:+.4f}, ICIR {self.icir:+.2f}, t={self.t_stat:+.2f}: "
            f"{self.strength} and {direction}"
        )

    def to_dict(self) -> dict:
        return {
            "factor": self.factor, "horizon_days": self.horizon_days,
            "method": self.method, "n_periods": self.n_periods,
            "mean_ic": round(self.mean_ic, 5), "ic_std": round(self.ic_std, 5),
            "icir": round(self.icir, 4), "t_stat": round(self.t_stat, 3),
            "p_value": round(self.p_value, 5), "hit_rate": round(self.hit_rate, 4),
            "mean_breadth": round(self.mean_breadth, 1),
            "interpretable": self.interpretable, "strength": self.strength,
            "survives_fdr": self.survives_fdr, "verdict": self.verdict,
        }


def ic_series(
    factor_panel: pd.DataFrame, forward_returns: pd.DataFrame, method: str = "rank",
) -> pd.Series:
    """One IC per period. Index = period, columns = symbols, aligned on both."""
    periods = factor_panel.index.intersection(forward_returns.index)
    symbols = factor_panel.columns.intersection(forward_returns.columns)

    values = {}
    for period in periods:
        values[period] = information_coefficient(
            factor_panel.loc[period, symbols],
            forward_returns.loc[period, symbols],
            method=method,
        )
    return pd.Series(values, dtype=float).sort_index()


def summarise_ic(
    values: pd.Series | list[float], factor: str = "factor",
    horizon_days: int = 21, method: str = "rank",
    breadth: pd.Series | list[float] | None = None,
) -> ICReport:
    """Turn a series of per-period ICs into something quotable."""
    series = pd.Series(values, dtype=float).dropna()
    n = len(series)

    if n == 0:
        return ICReport(
            factor=factor, n_periods=0, mean_ic=float("nan"), ic_std=float("nan"),
            icir=float("nan"), t_stat=float("nan"), p_value=1.0, hit_rate=float("nan"),
            mean_breadth=0.0, horizon_days=horizon_days, method=method,
        )

    mean = float(series.mean())
    # Sample standard deviation: with ddof=0 the ICIR is inflated, most at the
    # small sample sizes where it is already least trustworthy.
    std = float(series.std(ddof=1)) if n > 1 else float("nan")

    if n > 1 and std and std > 1e-12:
        icir = mean / std
        t_stat = icir * math.sqrt(n)      # n periods, NOT n stocks
        p_value = t_two_sided_p(t_stat, df=n - 1)
    else:
        icir = t_stat = float("nan")
        p_value = 1.0

    mean_breadth = (
        float(pd.Series(breadth, dtype=float).dropna().mean()) if breadth is not None else 0.0
    )

    return ICReport(
        factor=factor, n_periods=n, mean_ic=mean, ic_std=std, icir=icir,
        t_stat=t_stat, p_value=p_value,
        hit_rate=float((series > 0).mean()), mean_breadth=mean_breadth,
        horizon_days=horizon_days, method=method,
        per_period=[round(v, 5) for v in series.tolist()],
    )


def evaluate_factor(
    factor_panel: pd.DataFrame, forward_returns: pd.DataFrame,
    factor: str = "factor", horizon_days: int = 21, method: str = "rank",
) -> ICReport:
    values = ic_series(factor_panel, forward_returns, method=method)
    breadth = (factor_panel.notna() & forward_returns.notna()).sum(axis=1)
    return summarise_ic(
        values, factor=factor, horizon_days=horizon_days, method=method, breadth=breadth,
    )


def evaluate_factors(
    panels: dict[str, pd.DataFrame], forward_returns: pd.DataFrame,
    horizon_days: int = 21, method: str = "rank", fdr: float = 0.10,
) -> dict[str, ICReport]:
    """Every factor, corrected for the fact that we tested every factor.

    This is the entry point to prefer. Calling `evaluate_factor` in a loop and
    reporting the winner is exactly the procedure that manufactures alpha out
    of noise.
    """
    reports = {
        name: evaluate_factor(panel, forward_returns, name, horizon_days, method)
        for name, panel in panels.items()
    }

    testable = [r for r in reports.values() if r.interpretable]
    if testable:
        survives = benjamini_hochberg([r.p_value for r in testable], fdr=fdr)
        for report, passed in zip(testable, survives):
            report.survives_fdr = passed

    return reports


# ===========================================================================
# decay and turnover
# ===========================================================================


def ic_decay(
    factor_panel: pd.DataFrame, returns: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 10, 21, 63), method: str = "rank",
) -> dict[int, ICReport]:
    """How long the signal survives.

    A factor whose IC is gone by day five is a different product from one that
    holds for a quarter: it decides the holding period, and therefore whether
    the edge can clear its own transaction costs.
    """
    out: dict[int, ICReport] = {}
    for horizon in horizons:
        forward = forward_returns_from_prices(returns, horizon)
        out[horizon] = evaluate_factor(
            factor_panel, forward, factor=f"h{horizon}", horizon_days=horizon, method=method,
        )
    return out


def half_life(decay: dict[int, ICReport]) -> float:
    """Horizon at which |IC| has fallen to half its best value.

    `nan` when it never does, which is itself informative - it usually means
    too few periods rather than an eternal signal.
    """
    points = sorted(
        (h, abs(r.mean_ic)) for h, r in decay.items() if math.isfinite(r.mean_ic)
    )
    if not points:
        return float("nan")

    peak = max(value for _, value in points)
    if peak <= 0:
        return float("nan")

    for horizon, value in points:
        if value <= peak / 2:
            return float(horizon)
    return float("nan")


def forward_returns_from_prices(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return over the NEXT `horizon` rows, aligned to the decision date.

    The shift is the whole point: aligning a factor with the return of the
    period it was computed in measures nothing but look-ahead.
    """
    return prices.pct_change(horizon).shift(-horizon)


def factor_autocorrelation(factor_panel: pd.DataFrame, lag: int = 1) -> float:
    """How stable the ordering is period to period.

    Low autocorrelation means the factor reshuffles constantly, which means
    turnover, which means costs. A signal with an IC of 0.04 and 400% annual
    turnover is worse than one with 0.03 that barely moves.
    """
    values = []
    ranked = factor_panel.rank(axis=1)
    for i in range(lag, len(ranked)):
        a, b = ranked.iloc[i - lag], ranked.iloc[i]
        both = a.notna() & b.notna()
        if both.sum() >= MIN_BREADTH:
            x, y = a[both], b[both]
            if x.std() > 1e-12 and y.std() > 1e-12:
                values.append(float(np.corrcoef(x, y)[0, 1]))
    return float(np.mean(values)) if values else float("nan")


def quantile_spread(
    factor_panel: pd.DataFrame, forward_returns: pd.DataFrame, quantiles: int = 5,
) -> dict:
    """Return of the top bucket minus the bottom one.

    The IC says the ordering is right; this says whether acting on it pays. A
    factor can have a respectable IC driven entirely by the middle of the
    distribution, where nobody trades.
    """
    periods = factor_panel.index.intersection(forward_returns.index)
    top_returns, bottom_returns, spreads = [], [], []

    for period in periods:
        factor = factor_panel.loc[period].dropna()
        future = forward_returns.loc[period].dropna()
        shared = factor.index.intersection(future.index)
        if len(shared) < max(MIN_BREADTH, quantiles * 2):
            continue

        factor, future = factor[shared], future[shared]
        try:
            buckets = pd.qcut(factor.rank(method="first"), quantiles, labels=False)
        except ValueError:
            continue

        top = float(future[buckets == quantiles - 1].mean())
        bottom = float(future[buckets == 0].mean())
        top_returns.append(top)
        bottom_returns.append(bottom)
        spreads.append(top - bottom)

    if not spreads:
        return {"periods": 0, "mean_spread": float("nan"), "monotonic": None}

    series = pd.Series(spreads)
    std = float(series.std(ddof=1)) if len(series) > 1 else float("nan")
    t_stat = (
        float(series.mean() / std * math.sqrt(len(series)))
        if std and std > 1e-12 else float("nan")
    )

    return {
        "periods": len(spreads),
        "mean_spread": round(float(series.mean()), 5),
        "mean_top": round(float(np.mean(top_returns)), 5),
        "mean_bottom": round(float(np.mean(bottom_returns)), 5),
        "hit_rate": round(float((series > 0).mean()), 4),
        "t_stat": round(t_stat, 3) if math.isfinite(t_stat) else None,
        "quantiles": quantiles,
    }


# ===========================================================================
# scoring profiles: Stage 6 (QUERY_ROUTING §5b rule 12)
# ===========================================================================

LABEL_SIGNIFICANT = "significant"
LABEL_NOT_SIGNIFICANT = "not significant"
LABEL_INVERTED = "inverted"
LABEL_CANNOT_TELL = "cannot tell yet"

# Only for the "what correction removed" count shown beside the BH result. Nothing is labelled
# significant at this level; the label comes from Benjamini-Hochberg alone.
NOMINAL_ALPHA = 0.05

# Two ranked lists decided this close together share one forward window: they are one period.
SAME_PERIOD = pd.Timedelta(days=1)


def _num(value: float, digits: int) -> float | None:
    """A finite value rounded for display; None - never 0.0 - when it was not measured."""
    return round(float(value), digits) if value is not None and math.isfinite(value) else None


def _periods(cross_sections: list[dict], window: pd.Timedelta) -> tuple[list[list[dict]], int]:
    """Group ranked lists into non-overlapping periods; returns (periods, lists skipped).

    A period starts at the earliest list not yet used and takes every list decided within
    `SAME_PERIOD` of it (they share a forward window). Lists decided after that but before the
    window has passed would overlap it - their returns are mostly the same days - and are
    skipped, not counted as fresh evidence. Overlapping windows are the time-series twin of
    treating breadth as sample size: they inflate the t-statistic.
    """
    periods: list[list[dict]] = []
    skipped = 0
    start = None
    for cs in sorted(cross_sections, key=lambda c: (c["decided"], str(c["key"]))):
        if start is None or cs["decided"] >= start + window:
            start = cs["decided"]
            periods.append([cs])
        elif cs["decided"] - start < SAME_PERIOD:
            periods[-1].append(cs)
        else:
            skipped += 1
    return periods, skipped


def profile_ic(
    observations, window_days: dict[int, float], fdr: float = 0.10,
) -> dict:
    """Rank IC of each scoring profile against the return that followed, per horizon.

    `observations`: one mapping per scored name, with `profile`, `horizon` (sessions),
    `cross_section` (the ranked list it belonged to), `decided` (datetime), `symbol`, `score`
    (the unrounded profile score) and `forward` (the return over the horizon, or None while it
    has not matured). A score of None is not a score and is ignored, never read as 0.

    One ranked list gives one cross-sectional Spearman IC; lists in the same period are
    averaged into that period's IC, and the t-statistic uses the number of non-overlapping
    periods, never the number of names. Benjamini-Hochberg runs across EVERY profile x horizon
    test together - running it per profile, or per horizon, is exactly the procedure that finds
    a winner in noise. Below `MIN_PERIODS` periods a test is not in the family and says
    "cannot tell yet".
    """
    groups: dict[tuple[str, int], dict] = {}
    for obs in observations:
        score = obs.get("score")
        if obs.get("profile") is None or score is None or not math.isfinite(float(score)):
            continue
        group = groups.setdefault(
            (str(obs["profile"]), int(obs["horizon"])), {"lists": {}, "unmatured": 0})
        forward = obs.get("forward")
        if forward is None or not math.isfinite(float(forward)):
            group["unmatured"] += 1
            continue
        cs = group["lists"].setdefault(
            obs["cross_section"], {"key": obs["cross_section"], "decided": pd.Timestamp(obs["decided"]),
                                   "names": {}})
        cs["decided"] = min(cs["decided"], pd.Timestamp(obs["decided"]))
        cs["names"].setdefault(str(obs["symbol"]), (float(score), float(forward)))

    tests: list[dict] = []
    for (profile, horizon), group in sorted(groups.items()):
        window = pd.Timedelta(days=float(window_days[horizon]))
        periods, skipped = _periods(list(group["lists"].values()), window)

        period_ics, used = [], []
        for period in periods:
            ics = []
            for cs in period:
                scores, forwards = zip(*cs["names"].values())
                ics.append(information_coefficient(np.array(scores), np.array(forwards)))
                used.append(cs)
            finite = [v for v in ics if math.isfinite(v)]
            period_ics.append(float(np.mean(finite)) if finite else float("nan"))

        report = summarise_ic(period_ics, factor=profile, horizon_days=horizon)

        spread = {"periods": 0, "mean_spread": None, "mean_top": None, "mean_bottom": None,
                  "hit_rate": None}
        if used:
            index = [str(cs["key"]) for cs in used]
            factor = pd.DataFrame([{s: v[0] for s, v in cs["names"].items()} for cs in used], index=index)
            future = pd.DataFrame([{s: v[1] for s, v in cs["names"].items()} for cs in used], index=index)
            raw = quantile_spread(factor, future)
            # Its own t-statistic treats every list as a period; the IC's t is the one to read.
            spread = {"periods": raw["periods"], "mean_spread": _num(raw["mean_spread"], 5),
                      "mean_top": _num(raw.get("mean_top", float("nan")), 5),
                      "mean_bottom": _num(raw.get("mean_bottom", float("nan")), 5),
                      "hit_rate": _num(raw.get("hit_rate", float("nan")), 4)}

        tests.append({
            "profile": profile, "horizon_sessions": horizon, "report": report,
            "lists": len(used), "overlapping_skipped": skipped,
            "names": sum(len(cs["names"]) for cs in used), "unmatured": group["unmatured"],
            "quantile_spread": spread,
        })

    family = [t for t in tests if t["report"].interpretable]
    survives = benjamini_hochberg([t["report"].p_value for t in family], fdr=fdr)
    for test, passed in zip(family, survives):
        test["report"].survives_fdr = passed
    m = len(family)

    out_tests = []
    for t in tests:
        r: ICReport = t["report"]
        tested = r.interpretable
        if not tested:
            label = LABEL_CANNOT_TELL
            reason = (f"cannot tell yet: {r.n_periods} non-overlapping period(s) with at least "
                      f"{MIN_BREADTH} scored, matured names; {MIN_PERIODS} are needed")
        elif r.survives_fdr and r.mean_ic < 0:
            label = LABEL_INVERTED
            reason = (f"rank IC {r.mean_ic:+.4f} is negative and survives Benjamini-Hochberg across "
                      f"all {m} profile x horizon tests: the profile orders names backwards")
        elif r.survives_fdr:
            label = LABEL_SIGNIFICANT
            reason = (f"rank IC {r.mean_ic:+.4f} survives Benjamini-Hochberg at FDR {fdr} across "
                      f"all {m} profile x horizon tests")
        else:
            label = LABEL_NOT_SIGNIFICANT
            reason = (f"rank IC {r.mean_ic:+.4f} (p={r.p_value:.3f}) does not survive correction "
                      f"across all {m} profile x horizon tests - treat as noise")
        spread = t["quantile_spread"]
        agrees = (None if not tested or spread["mean_spread"] is None or spread["mean_spread"] == 0
                  else (spread["mean_spread"] > 0) == (r.mean_ic > 0))
        out_tests.append({
            "profile": t["profile"], "horizon_sessions": t["horizon_sessions"], "label": label,
            "reason": reason, "periods": r.n_periods, "periods_needed": MIN_PERIODS,
            "lists": t["lists"], "overlapping_skipped": t["overlapping_skipped"],
            "names": t["names"], "unmatured": t["unmatured"],
            "mean_ic": _num(r.mean_ic, 5),
            # Not in the family below MIN_PERIODS: an uncorrected p there is the number that
            # gets misread, so it is not shown.
            "icir": _num(r.icir, 4) if tested else None,
            "t_stat": _num(r.t_stat, 3) if tested else None,
            "p_value": _num(r.p_value, 5) if tested else None,
            "survives_fdr": r.survives_fdr if tested else None,
            "hit_rate": _num(r.hit_rate, 4),
            "quantile_spread": spread,
            "spread_agrees": agrees,
        })

    discoveries = sum(1 for t in out_tests if t["label"] in (LABEL_SIGNIFICANT, LABEL_INVERTED))
    return {
        "measured": m > 0, "tests": out_tests, "tested": m, "fdr": fdr,
        "discoveries": discoveries,
        "nominal_below_0_05": sum(1 for t in family if t["report"].p_value < NOMINAL_ALPHA),
        "min_periods": MIN_PERIODS, "min_breadth": MIN_BREADTH,
    }
