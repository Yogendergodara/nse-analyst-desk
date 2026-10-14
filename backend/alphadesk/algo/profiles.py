"""Profile scoring: the same arithmetic for every profile (QUERY_ROUTING §5b, H5).

A **profile** is a declared set of sleeve weights. A **sleeve** is a group of features (momentum,
quality, value ...) whose members can differ by sector (`SECTOR_SLEEVES`, H5c). `score_profile`
turns raw feature values into one profile score per symbol, and an order.

The rules this module enforces, and nothing else in the system re-implements:

2. Missing is `None`. It is never 0 and never imputed; a name with no value for a feature simply
   does not contribute to that feature, and is not part of its distribution.
3. A feature is used only if it is measured for at least `COVERAGE_MIN` of the symbols it applies
   to. Otherwise it is dropped for this request, its weight goes to its sleeve-mates, and the trace
   says so.
4. Standardise within the eligible set: winsorise at the 2.5th/97.5th percentiles then z-score for
   20+ names; percentile ranks below that. Within sector when two sectors have five names each.
5. Direction is declared per feature (`higher_is_better`), never inferred from data.
6. A sleeve score is the weighted mean of its available features.
7. The profile score is the weighted mean of the available sleeves; under `SLEEVE_WEIGHT_MIN` of
   the weight the symbol is not ranked and says how many sleeves it had.
8. Regime multipliers scale sleeve weights, then the weights are renormalised.
9. Order: score descending, then lower illiquidity, then symbol - fully deterministic.
11. The score is kept unrounded; only `display` rounds.

The constants are POLICY BOUNDS with a written reason, not fitted values. Changing one needs a
reason in the commit, never "the mock looked better".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

import numpy as np

from alphadesk.algo import factors as _factors
from alphadesk.algo.ic import _rank
from alphadesk.domain import concepts as _concepts

# A feature measured for fewer than this share of the names it applies to says too little about the
# set to rank on (a 50%-covered ratio ranks the covered half against itself and ignores the rest).
COVERAGE_MIN = 0.70
# Clip at the 2.5th / 97.5th percentiles before z-scoring: a data error must not flatten everyone.
WINSOR = (0.025, 0.975)
# Below this many names in a group a z-score's mean and deviation are too noisy to trust; ranks are
# robust at small n.
Z_MIN_N = 20
# Below this many names there is no cross-sectional ranking to speak of (label, not filter).
RANK_MIN_N = 15
# Fewer sleeves than this share of the profile's weight and the score is a guess from a fragment.
SLEEVE_WEIGHT_MIN = 0.60
# Sector-neutral when at least 2 sectors each have at least 5 names.
SECTOR_NEUTRAL_MIN = (2, 5)

_EPS = 1e-9


@dataclass(frozen=True)
class Feature:
    id: str
    higher_is_better: bool
    # Why a feature may never be measured (no vendor field, needs multi-year history). Shown in the
    # trace beside its "measured for 0 of N" so a dropped metric explains itself.
    note: str = ""


@dataclass(frozen=True)
class Profile:
    id: str
    weights: dict[str, float]                 # sleeve -> weight, sums to 1
    source: str                               # where the weights come from: a rule, a paper, a prior
    order_by: str = "profile_score"
    # A profile whose sleeves are not the default five (the startup profile) names its own; every
    # symbol is scored on these, whatever its sector.
    sleeve_spec: dict | None = None
    # Sleeves this profile fills its own way while keeping the sector's other sleeves (the QMJ
    # quality sleeve of size.small and preset.beginner), except in `override_exempt` sleeve groups.
    sleeve_overrides: dict | None = None
    override_exempt: frozenset = frozenset()

    def __post_init__(self) -> None:
        if not self.weights or any(w < 0 for w in self.weights.values()):
            raise ValueError(f"profile {self.id}: weights must be non-negative and non-empty")
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError(f"profile {self.id}: weights sum to {sum(self.weights.values())}, not 1")


# sleeve -> {feature id: weight within the sleeve}
SleeveSpec = dict[str, dict[str, float]]


@dataclass
class SymbolScore:
    symbol: str
    score: float | None                       # unrounded; None when not ranked
    ranked: bool
    sleeves: dict[str, float | None]
    sleeves_used: int
    sleeves_total: int
    flag: str | None = None
    # Why this name scored what it did: per sleeve, its effective weight x sleeve score, and per
    # measure, effective weight x standardised value (sign already flipped where lower is better).
    # Exact for a linear profile: the contributions sum to `score`. Empty when not ranked.
    contributions: list[dict] = field(default_factory=list)

    @property
    def display(self) -> float | None:
        return None if self.score is None else round(self.score, 1)


@dataclass
class ProfileResult:
    profile_id: str
    scores: dict[str, SymbolScore]
    order: list[str]                          # ranked symbols, best first
    unranked: list[str]
    dropped_features: list[dict] = field(default_factory=list)
    method: str = "z"                         # z | percentile | mixed
    sector_neutral: bool = False
    sleeve_weights: dict[str, float] = field(default_factory=dict)
    regime: dict[str, float] = field(default_factory=dict)
    # A sleeve the design fills with several measures that, after the coverage rule, rests on ONE
    # (pharma quality on gross margin when ROCE and ROE are unmeasured). Said, not hidden.
    thin_sleeves: list[dict] = field(default_factory=list)
    # A measure that WAS scored but is a weaker version of what its name promises (MEASURE_CAVEATS).
    caveats: list[dict] = field(default_factory=list)

    def trace_lines(self) -> str:
        lines = [f"{d['feature']} dropped: measured for {d['measured']} of {d['of']}"
                 + (f" ({d['note']})" if d.get("note") else "") for d in self.dropped_features]
        lines += [t["text"] for t in self.thin_sleeves]
        lines += [c["text"] for c in self.caveats]
        lines.append(f"standardised by {self.method}"
                     + (", within sector" if self.sector_neutral else ", across the whole set"))
        if self.regime:
            lines.append("regime multipliers: " + ", ".join(
                f"{k} x{v:g}" for k, v in sorted(self.regime.items())))
        return "\n".join(lines)


def _finite(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _standardise(values: np.ndarray) -> tuple[np.ndarray, str]:
    """(standardised values, method) for one group. Rule 4."""
    m = len(values)
    if m < 2:
        return np.zeros(m), "percentile"
    if m >= Z_MIN_N:
        lo, hi = np.percentile(values, [WINSOR[0] * 100, WINSOR[1] * 100], method="nearest")
        clipped = np.clip(values, lo, hi)
        std = float(clipped.std())
        if std < _EPS:
            return np.zeros(m), "z"
        return (clipped - clipped.mean()) / std, "z"
    # Percentile rank in (0, 1), rescaled so a uniform spread has unit variance like a z-score.
    pct = (_rank(values) - 0.5) / m
    return (pct - 0.5) * math.sqrt(12.0), "percentile"


def _sector_neutral(symbols: list[str], sectors: Mapping[str, str]) -> bool:
    counts: dict[str, int] = {}
    for s in symbols:
        counts[sectors.get(s, "UNKNOWN")] = counts.get(sectors.get(s, "UNKNOWN"), 0) + 1
    need_sectors, need_names = SECTOR_NEUTRAL_MIN
    return sum(1 for c in counts.values() if c >= need_names) >= need_sectors


def _contributions(symbol: str, have: list[str], sleeve_weights: Mapping[str, float],
                   available: float, sleeve_scores: Mapping[str, float | None],
                   spec: SleeveSpec, standardised: Mapping[str, Mapping[str, float]],
                   raw: Mapping[str, Mapping[str, float | None]]) -> list[dict]:
    """The score taken apart, exactly as rules 6 and 7 put it together: a sleeve contributes its
    weight renormalised over the sleeves this name has, times its score; a measure contributes that
    sleeve weight times its weight renormalised over the measures this name has, times its z."""
    out = []
    for sl in have:
        w_sl = sleeve_weights[sl] / available
        usable = {fid: w for fid, w in spec.get(sl, {}).items()
                  if fid in standardised and symbol in standardised[fid] and w > 0}
        total = sum(usable.values())
        out.append({
            "sleeve": sl, "weight": w_sl, "score": sleeve_scores[sl],
            "contribution": w_sl * float(sleeve_scores[sl]),
            "measures": [{"feature": fid, "weight": w / total, "raw": _num(raw[symbol].get(fid)),
                          "z": standardised[fid][symbol],
                          "contribution": w_sl * (w / total) * standardised[fid][symbol]}
                         for fid, w in sorted(usable.items())]})
    return out


def score_profile(
    profile: Profile,
    raw: Mapping[str, Mapping[str, float | None]],
    sectors: Mapping[str, str],
    sleeves_for: Callable[[str], SleeveSpec],
    *,
    features: Mapping[str, Feature],
    regime: Mapping[str, float] | None = None,
    illiquidity: Mapping[str, float | None] | None = None,
) -> ProfileResult:
    """Score and order every symbol in `raw` under `profile`."""
    symbols = sorted(raw)
    illiquidity = illiquidity or {}
    specs = {s: sleeves_for(s) for s in symbols}
    sleeve_ids = [sl for sl, w in profile.weights.items() if w > 0]
    total_sleeves = len(sleeve_ids)

    # Rule 8: regime multipliers on the sleeve weights, renormalised.
    multipliers = {sl: float(regime.get(sl, 1.0)) for sl in sleeve_ids} if regime else {}
    scaled = {sl: profile.weights[sl] * multipliers.get(sl, 1.0) for sl in sleeve_ids}
    norm = sum(scaled.values()) or 1.0
    sleeve_weights = {sl: w / norm for sl, w in scaled.items()}

    # Which symbols does each feature apply to, and where is it measured? (rules 2, 3)
    applicable: dict[str, list[str]] = {}
    for s in symbols:
        for sleeve, members in specs[s].items():
            if sleeve not in sleeve_weights:
                continue
            for fid in members:
                if fid not in applicable.setdefault(fid, []):
                    applicable[fid].append(s)
    dropped: list[dict] = []
    standardised: dict[str, dict[str, float]] = {}
    neutral = _sector_neutral(symbols, sectors)
    methods: set[str] = set()

    for fid in sorted(applicable):
        feature = features[fid]
        where = applicable[fid]
        measured = [s for s in where if _finite(raw[s].get(fid))]
        if len(measured) < COVERAGE_MIN * len(where) - _EPS:
            dropped.append({"feature": fid, "measured": len(measured), "of": len(where),
                            "note": feature.note})
            continue
        groups: dict[str, list[str]] = {}
        if neutral:
            by_sector: dict[str, list[str]] = {}
            for s in measured:
                by_sector.setdefault(sectors.get(s, "UNKNOWN"), []).append(s)
            small = [s for sec, members in by_sector.items()
                     if len(members) < SECTOR_NEUTRAL_MIN[1] for s in members]
            groups = {sec: m for sec, m in by_sector.items() if len(m) >= SECTOR_NEUTRAL_MIN[1]}
            if small:            # too few in their own sector to standardise there: pool them
                groups["__pooled__"] = small
        else:
            groups = {"__all__": measured}
        out: dict[str, float] = {}
        for members in groups.values():
            z, method = _standardise(np.array([float(raw[s][fid]) for s in members]))
            methods.add(method)
            if not feature.higher_is_better:                                   # rule 5
                z = -z
            out.update({s: float(v) for s, v in zip(members, z)})
        standardised[fid] = out

    # Rules 6 and 7.
    scores: dict[str, SymbolScore] = {}
    for s in symbols:
        sleeve_scores: dict[str, float | None] = {}
        for sleeve in sleeve_ids:
            members = specs[s].get(sleeve, {})
            usable = {fid: w for fid, w in members.items()
                      if fid in standardised and s in standardised[fid] and w > 0}
            if not usable:
                sleeve_scores[sleeve] = None
                continue
            total = sum(usable.values())
            sleeve_scores[sleeve] = sum(w * standardised[fid][s] for fid, w in usable.items()) / total
        have = [sl for sl in sleeve_ids if sleeve_scores[sl] is not None]
        available = sum(sleeve_weights[sl] for sl in have)
        used = len(have)
        if available < SLEEVE_WEIGHT_MIN - _EPS:
            scores[s] = SymbolScore(
                s, None, False, sleeve_scores, used, total_sleeves,
                f"insufficient data: scored on {used} of {total_sleeves} sleeves")
            continue
        value = sum(sleeve_weights[sl] * sleeve_scores[sl] for sl in have) / available
        flag = None if used == total_sleeves else f"scored on {used} of {total_sleeves} sleeves"
        scores[s] = SymbolScore(s, float(value), True, sleeve_scores, used, total_sleeves, flag,
                                _contributions(s, have, sleeve_weights, available, sleeve_scores,
                                               specs[s], standardised, raw))

    # Rule 9.
    ranked = [s for s in symbols if scores[s].ranked]

    def key(symbol: str) -> tuple[float, float, str]:
        amihud = illiquidity.get(symbol)
        return (-scores[symbol].score, float(amihud) if _finite(amihud) else math.inf, symbol)

    order = sorted(ranked, key=key)
    method = "z" if methods == {"z"} else "percentile" if methods <= {"percentile"} else "mixed"

    thin: list[dict] = []
    seen: set[tuple] = set()
    for s in symbols:
        sector = sectors.get(s, "UNKNOWN")
        for sleeve in sleeve_ids:
            prescribed = sorted(f for f, w in specs[s].get(sleeve, {}).items() if w > 0)
            if len(prescribed) < 2 or (sector, sleeve, tuple(prescribed)) in seen:
                continue
            seen.add((sector, sleeve, tuple(prescribed)))
            left = [f for f in prescribed if f in standardised]
            if len(left) == 1:
                missing = [f for f in prescribed if f != left[0]]
                thin.append({
                    "sector": sector, "sleeve": sleeve, "rests_on": left[0], "unmeasured": missing,
                    "text": (f"{sector} {sleeve.replace('_', ' ')} rests on "
                             f"{left[0].replace('_', ' ')} alone ("
                             + ", ".join(m.replace("_", " ") for m in missing) + " not measured)")})
    caveats = [{"feature": f, "text": MEASURE_CAVEATS[f]} for f in sorted(standardised)
               if f in MEASURE_CAVEATS]
    return ProfileResult(
        profile_id=profile.id, scores=scores, order=order,
        unranked=[s for s in symbols if not scores[s].ranked], dropped_features=dropped,
        method=method if methods else "z", sector_neutral=neutral, sleeve_weights=sleeve_weights,
        regime=multipliers if regime else {}, thin_sleeves=thin, caveats=caveats)


# =============================================================================================
# Rank range by bootstrap (H27, N10; Efron 1979)
# =============================================================================================
# "Rank 3" and "rank 3, could be anywhere from 2 to 9" are different claims. Each draw resamples the
# eligible names with replacement and runs `score_profile` on the resample unchanged, so coverage,
# winsorisation, z-or-percentile and sector neutrality are all recomputed on it. A name's rank in a
# draw is its position in a set of the original size n: from 1 + n x (share scoring above it) to
# n x (share scoring above it or level with it), so a tie spans its whole block and identical names
# read "anywhere from 1 to n", never a confident "1". A name absent from a draw (about 37% of draws)
# has no rank in it. Seeded: the same request gives the same range. The counts are policy.
#
# What it measures: how much a rank depends on which peers happen to be in the set (the
# standardisation is refitted on each resample). It treats each name's own figures as exact, so it
# says nothing about whether the signal is real; that is the IC's job.
BOOTSTRAP_DRAWS = 200
BOOTSTRAP_SEED = 0
# Fewer draws than this containing the name and its range is not reported.
BOOTSTRAP_MIN_DRAWS = 50
_SEP = "\x00"


def rank_ranges(profile: Profile, raw: Mapping[str, Mapping[str, float | None]],
                sectors: Mapping[str, str], sleeves_for: Callable[[str], SleeveSpec], *,
                features: Mapping[str, Feature], regime: Mapping[str, float] | None = None,
                draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict[str, tuple[int, int]]:
    """5th-95th percentile bootstrap rank per symbol, best = 1. Absent for a name ranked in fewer
    than BOOTSTRAP_MIN_DRAWS draws."""
    symbols = sorted(raw)
    n = len(symbols)
    if n < 2:
        return {}
    rng = np.random.default_rng(seed)
    best: dict[str, list[float]] = {s: [] for s in symbols}
    worst: dict[str, list[float]] = {s: [] for s in symbols}
    for _ in range(draws):
        pick = rng.integers(0, n, n)
        keys = [f"{symbols[i]}{_SEP}{k}" for k, i in enumerate(pick)]
        res = score_profile(
            profile, {k: raw[symbols[i]] for k, i in zip(keys, pick)},
            {k: sectors.get(symbols[i], "UNKNOWN") for k, i in zip(keys, pick)},
            lambda k: sleeves_for(k.split(_SEP)[0]), features=features, regime=regime)
        scored = [(k.split(_SEP)[0], res.scores[k].score) for k in keys if res.scores[k].ranked]
        names = np.array([s for s, _ in scored])
        values = np.array([v for _, v in scored], dtype=float)
        m = len(scored)
        for s in set(names):
            v = values[names == s][0]
            others = values[names != s]                # a name's own copies are not a tie with it
            above, level = float(np.sum(others > v)), float(np.sum(others == v))
            best[s].append(1.0 + n * above / m)
            worst[s].append(1.0 + n * (above + level) / m)
    out: dict[str, tuple[int, int]] = {}
    for s in symbols:
        if len(best[s]) >= BOOTSTRAP_MIN_DRAWS:
            lo, hi = np.percentile(best[s], 5), np.percentile(worst[s], 95)
            out[s] = (max(1, int(math.floor(lo))), min(n, int(math.ceil(hi))))
    return out


# =============================================================================================
# Features, default sleeves, profile composition (H5a)
# =============================================================================================


# Every feature declares its direction (rule 5). Adding a feature means adding it here.
FEATURES: dict[str, Feature] = {f.id: f for f in (
    Feature("rel_strength", True),
    Feature("dist_from_52w_high", True),          # 0 at the high, negative below it: closer is better
    Feature("realised_vol", False),
    Feature("gross_profitability", True),
    Feature("roce", True),
    Feature("roe", True),
    Feature("debt_equity", False),
    Feature("pe", False),
    Feature("pb", False),
    Feature("rev_growth_yoy", True),
    Feature("profit_growth_yoy", True),
    # Technical tilts (H17, computed by algo/technical_tilts.py from the price history).
    Feature("expected_reversion", True),
    Feature("rsi14", False),                      # lower = more oversold
    Feature("resistance_gap_atr", True),
    Feature("adx_trend_confirmed", True),
    Feature("volume_ratio", True),
)}

# sleeve -> {feature: weight within the sleeve}. Where a vendor lacks a feature (Yahoo has no ROCE,
# the mock has no ROE) the coverage rule drops it for the request and its sleeve-mates take the
# weight; nothing here is ever filled with a default.
DEFAULT_SLEEVES: SleeveSpec = {
    "momentum": {"rel_strength": 0.6, "dist_from_52w_high": 0.4},
    "low_vol": {"realised_vol": 1.0},
    "quality": {"gross_profitability": 0.4, "roce": 0.2, "roe": 0.2, "debt_equity": 0.2},
    "value": {"pe": 0.7, "pb": 0.3},
    "growth": {"rev_growth_yoy": 0.6, "profit_growth_yoy": 0.4},
    # Weighted only by tilt.contrarian / tilt.breakout (H17); inert under every other profile.
    "reversion": {"expected_reversion": 0.6, "rsi14": 0.4},
    "breakout": {"resistance_gap_atr": 0.5, "adx_trend_confirmed": 0.25, "volume_ratio": 0.25},
}


def default_sleeves(_symbol: str) -> SleeveSpec:
    return DEFAULT_SLEEVES


# Profiles of presets, keyed by the id a preset concept names in `Concept.profile`. Filled by the
# module that builds each preset (H8 beginner, H10 dividend, ...); empty until then.
PRESET_PROFILES: dict[str, Profile] = {}

DEFAULT_PROFILE = Profile(
    "default", dict(_factors.WEIGHTS),
    source="algo/factors.WEIGHTS - fixed in advance from the factor literature (STAT-4)")

# Horizon multipliers on the sleeve weights (§5.5), then renormalised. Declared priors.
HORIZON_MULTIPLIERS: dict[str, dict[str, float]] = {
    "swing": {},
    "positional": {"momentum": 0.8, "quality": 1.2},
    "long": {"momentum": 0.5, "quality": 1.5, "value": 1.3},
}


def _normalise(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items() if v > 0}


def tilt_weights(tilt_ids: list[str]) -> dict[str, float]:
    """Two tilts combine by averaging their weight vectors; more than two is refused."""
    if not tilt_ids or len(tilt_ids) > 2:
        raise ValueError("between one and two tilts")
    vectors = []
    for tid in tilt_ids:
        concept = _concepts.CATALOGUE.get(tid)
        if concept is None or concept.kind != "tilt" or not concept.tilt:
            raise ValueError(f"{tid} is not a tilt")
        vectors.append(concept.tilt)
    sleeves = sorted({k for v in vectors for k in v})
    return _normalise({k: sum(v.get(k, 0.0) for v in vectors) / len(vectors) for k in sleeves})


def apply_horizon(weights: Mapping[str, float], horizon: str) -> dict[str, float]:
    if horizon == "intraday":
        raise ValueError("intraday is refused: daily data only")
    mult = HORIZON_MULTIPLIERS[horizon]
    return _normalise({k: w * mult.get(k, 1.0) for k, w in weights.items()})


def build_profile(base: Profile | None = None, tilts: list[str] | None = None,
                  horizon: str = "swing") -> Profile:
    """base (preset / size profile / default) -> tilts -> horizon (§5.7.3).

    On the default base a tilt states the opinion, so it IS the weight vector. On a preset or size
    base, which is already an opinion, the tilts are averaged 50/50 with it.
    """
    base = base or DEFAULT_PROFILE
    weights = dict(base.weights)
    parts = [base.id]
    if tilts:
        t = tilt_weights(tilts)
        if base.id == DEFAULT_PROFILE.id:
            weights = t
        else:
            weights = _normalise({k: 0.5 * base.weights.get(k, 0.0) + 0.5 * t.get(k, 0.0)
                                  for k in set(base.weights) | set(t)})
        parts += tilts
    if horizon != "swing":
        weights = apply_horizon(weights, horizon)
        parts.append(f"horizon.{horizon}")
    return Profile("+".join(parts), weights, sleeve_spec=base.sleeve_spec,
                   sleeve_overrides=base.sleeve_overrides, override_exempt=base.override_exempt,
                   source=base.source
                   + (f"; tilts {tilts}" if tilts else "") + (f"; horizon {horizon}" if horizon != "swing" else ""))


def _num(value: object) -> float | None:
    return float(value) if _finite(value) else None


def raw_features(indicators: Mapping[str, object], fundamentals: Mapping[str, Mapping],
                 financials: Mapping[str, Mapping] | None = None) -> dict[str, dict[str, float | None]]:
    """Raw feature values per symbol, `None` wherever a value was not measured.

    Point in time (rule 1): a pure function of what it is handed. The indicators come from history
    up to the run's as_of and the statements are the latest filed; nothing here reads a clock or
    fetches anything.
    """
    financials = financials or {}
    out: dict[str, dict[str, float | None]] = {}
    for symbol, ind in indicators.items():
        fund = fundamentals.get(symbol) or {}
        derived = derived_features(financials.get(symbol))
        out[symbol] = {
            **derived,
            "rel_strength": _num(getattr(ind, "rel_strength", None)),
            "dist_from_52w_high": _num(getattr(ind, "dist_from_52w_high", None)),
            "realised_vol": _num(getattr(ind, "realised_vol", None)),
            "gross_profitability": _num(_factors.gross_profitability(financials.get(symbol))),
            "roce": _num(fund.get("roce")),
            "roe": _num(fund.get("roe")),
            "debt_equity": _num(fund.get("debt_equity")),
            "pe": _num(fund.get("pe")),
            "pb": _num(fund.get("pb")),
            "rev_growth_yoy": _num(fund.get("rev_growth_yoy")),
            "profit_growth_yoy": _num(fund.get("profit_growth_yoy")),
        }
    return out


# =============================================================================================
# Sector sleeves (H5c / H20, QUERY_ROUTING §5.7.2)
# =============================================================================================
# Some metrics are WRONG for some sectors, not merely weak: debt/equity and ROCE mean nothing for a
# bank (debt is its raw material); P/E at the top of a commodity cycle is cheapest exactly when the
# stock is most expensive. A sector therefore changes WHICH feature fills a sleeve; the weights still
# come from the profile.
#
# Only what the feeds provide can be measured. Where the design prescribes a metric no feed carries
# (net debt, interest expense, dividend history, a 5-year median of a multiple), it is DECLARED here
# with a note and left unmeasured: the coverage rule drops it with a visible reason, its sleeve-mates
# take the weight, and if the whole sleeve is unmeasurable the profile is scored on fewer sleeves
# and says so. It is never filled with a default, and it is never asked of the model.

_NO_HISTORY = "needs a multi-year history of this ratio; no feed provides one"
_NO_FIELD = "no vendor field for this in any configured feed"

FEATURES.update({f.id: f for f in (
    # Operating income / revenue. Not EBIT / revenue: Yahoo's EBIT is pre-tax profit plus interest
    # expense, so it carries interest and investment income (NAUKRI read 65% on EBIT, 32% on
    # operating income). EBIT stays in the statements for display and the forensic screens only.
    Feature("roa", True), Feature("operating_margin", True), Feature("gross_margin", True),
    Feature("asset_turnover", True), Feature("cash_conversion", True),
    Feature("debt_to_ebitda", False, "long-term debt only: the feed has no cash, so not NET debt"),
    Feature("ocf_to_ebitda", True), Feature("receivable_days", False), Feature("ocf_to_assets", True),
    # Market cap / revenue. Lower is cheaper. The value measure for loss-making platforms, which have
    # no P/E; on Yahoo the cap is today's and the revenue the last filed year, as P/E's earnings are.
    Feature("price_to_sales", False),
    # Prescribed by the design, not measurable today. Never filled in.
    Feature("ev_ebitda", False, "needs net debt; the feed has no cash balance"),
    Feature("ev_ebitda_vs_own_median", False, _NO_HISTORY),
    Feature("pe_vs_own_median", False, _NO_HISTORY),
    Feature("ebit_margin_vs_own_average", True, _NO_HISTORY),
    Feature("interest_coverage", True, "no interest-expense field in any configured feed"),
    Feature("dividend_yield", True, "measured only when the query asks for dividend payers (H10); "
                                    "other queries do not read the dividend record"),
    Feature("volume_growth", True, _NO_FIELD),
    Feature("inventory_turnover", True, "no inventory field in any configured feed"),
    Feature("capacity_addition", True, _NO_FIELD),
    Feature("rev_growth_3y_avg", True, _NO_HISTORY),
)})

# Said in the trace whenever the measure is actually scored, not only when it is dropped: the
# number is real but narrower than its name, and a reader comparing it to a broker's would be misled.
MEASURE_CAVEATS: dict[str, str] = {
    "debt_to_ebitda": ("debt/EBITDA uses long-term debt only: no feed carries cash or short-term "
                       "debt, so it is not net debt"),
}

_TECH = {sl: DEFAULT_SLEEVES[sl] for sl in ("momentum", "low_vol", "reversion", "breakout")}
_G = {"rev_growth_yoy": 0.6, "profit_growth_yoy": 0.4}

SECTOR_SLEEVES: dict[str, SleeveSpec] = {
    "banks": {**_TECH, "value": {"pb": 1.0}, "quality": {"roe": 0.6, "roa": 0.4},
              "growth": {"rev_growth_yoy": 0.5, "profit_growth_yoy": 0.5}},
    "holding": {**_TECH, "value": {"pb": 1.0}, "quality": {"roe": 1.0}},
    "it": {**_TECH, "value": {"pe": 1.0},
           "quality": {"operating_margin": 0.5, "cash_conversion": 0.5},
           "growth": dict(_G)},
    "pharma": {**_TECH, "value": {"pe": 1.0},
               "quality": {"gross_margin": 0.5, "roe": 0.25, "roce": 0.25}, "growth": dict(_G)},
    "cyclicals": {**_TECH, "value": {"ev_ebitda_vs_own_median": 0.6, "pb": 0.4},
                  "quality": {"ebit_margin_vs_own_average": 0.4, "interest_coverage": 0.2,
                              "operating_margin": 0.2, "roe": 0.2},
                  "growth": {"volume_growth": 0.4, "rev_growth_yoy": 0.4, "profit_growth_yoy": 0.2}},
    "specialty_chem": {**_TECH, "value": {"pe": 1.0},
                       "quality": {"gross_profitability": 0.4, "roce": 0.3, "asset_turnover": 0.3},
                       "growth": dict(_G)},
    "utilities": {**_TECH, "value": {"dividend_yield": 0.5, "pb": 0.5},
                  "quality": {"interest_coverage": 0.3, "debt_to_ebitda": 0.7},
                  "growth": {"capacity_addition": 0.5, "rev_growth_yoy": 0.5}},
    "fmcg": {**_TECH, "value": {"pe_vs_own_median": 1.0},
             "quality": {"gross_margin": 0.4, "roce": 0.3, "cash_conversion": 0.3},
             "growth": {"volume_growth": 0.4, "rev_growth_yoy": 0.6}},
    "durables": {**_TECH, "value": {"pe": 1.0},
                 "quality": {"roce": 0.4, "receivable_days": 0.3, "inventory_turnover": 0.3},
                 "growth": dict(_G)},
    "capital_goods": {**_TECH, "value": {"pe": 1.0},
                      "quality": {"roce": 0.4, "receivable_days": 0.3, "ocf_to_ebitda": 0.3},
                      "growth": dict(_G)},
    # The design lists no growth metric for oil & gas: the sleeve is absent, not zero.
    "energy": {**_TECH, "value": {"ev_ebitda_vs_own_median": 0.6, "pb": 0.4},
               "quality": {"debt_to_ebitda": 0.6, "interest_coverage": 0.4}},
    "telecom": {**_TECH, "value": {"ev_ebitda": 1.0},
                "quality": {"debt_to_ebitda": 0.5, "ocf_to_ebitda": 0.5},
                "growth": {"rev_growth_yoy": 1.0}},
    "realty": {**_TECH, "value": {"pb": 1.0}, "quality": {"debt_equity": 0.5, "ocf_to_assets": 0.5},
               "growth": {"rev_growth_3y_avg": 0.7, "rev_growth_yoy": 0.3}},
    # Many are loss-making, so P/E, ROE and profit growth are excluded (undefined or sign-flipped on a
    # loss), as P/E is for telecom. Value is price/sales; quality is how close the business is to
    # paying for itself (EBIT margin and operating cash per rupee of assets, both negative while it
    # burns cash, which is the point); growth is revenue alone.
    "internet": {**_TECH, "value": {"price_to_sales": 1.0},
                 "quality": {"gross_margin": 0.3, "operating_margin": 0.4, "ocf_to_assets": 0.3},
                 "growth": {"rev_growth_yoy": 1.0}},
    # Hospitals, diagnostics, devices: capital-heavy, so returns on capital and cash conversion of
    # EBITDA; hospitals trade on EV/EBITDA, which needs net debt no feed carries (declared, unmeasured,
    # P/E takes its weight).
    "healthcare_services": {**_TECH, "value": {"ev_ebitda": 0.4, "pe": 0.6},
                            "quality": {"roce": 0.3, "roe": 0.2, "operating_margin": 0.3,
                                        "ocf_to_ebitda": 0.2},
                            "growth": dict(_G)},
}

# Every sector the universe has. A sector missing here falls back to the default sleeves AND fails
# tests/test_sector_sleeves.py until someone maps it on purpose (the PUBLIC_ROUTES pattern).
SECTOR_GROUP: dict[str, str] = {
    "Banking": "banks", "Financials": "banks", "IT": "it", "Pharma": "pharma",
    "Chemicals": "specialty_chem", "Metals": "cyclicals", "Auto": "cyclicals",
    "Energy": "energy", "Power": "utilities", "Infra": "utilities", "FMCG": "fmcg",
    "Consumer Durables": "durables", "Capital Goods": "capital_goods",
    "Industrials": "capital_goods", "Telecom": "telecom", "Realty": "realty",
    "Internet & Consumer Tech": "internet", "Healthcare Services": "healthcare_services",
}

# A company tag (verbatim-quoted, see data/company_tags) moves a name to a different group.
TAG_GROUP: dict[tuple[str, str], str] = {
    ("Chemicals", "commodity_chemicals"): "cyclicals",
    ("Infra", "cement"): "cyclicals",
    ("Financials", "holding_co"): "holding",
}

# Metrics the design names as RESEARCH QUESTIONS for a group because no feed carries them. They are
# never scored - a model asked to estimate a NIM would be inventing a number.
RESEARCH_ONLY: dict[str, tuple[str, ...]] = {
    "banks": ("net interest margin", "gross/net NPA", "CASA ratio", "credit cost", "loan/AUM growth"),
    "holding": ("discount to net asset value",),
    "it": ("deal wins", "attrition", "margin stability across quarters"),
    "pharma": ("USFDA observations and warning letters", "R&D as a share of sales"),
    "cyclicals": ("capacity utilisation", "input-cost trend", "margin against its own cycle average"),
    "specialty_chem": ("customer concentration", "capex cycle"),
    "utilities": ("regulatory changes", "capacity addition"),
    "fmcg": ("rural demand", "input costs", "distribution reach", "volume growth"),
    "durables": ("demand cycle", "inventory turnover"),
    "capital_goods": ("order book as a multiple of sales", "order inflow"),
    "energy": ("refining and marketing margins", "government pricing"),
    "telecom": ("ARPU", "subscriber additions", "spectrum dues"),
    "realty": ("pre-sales and bookings", "land bank"),
    "internet": ("GMV or order growth", "take rate", "contribution margin", "cash burn and runway",
                 "path to profitability", "customer acquisition cost"),
    "healthcare_services": ("average revenue per occupied bed", "bed occupancy", "bed additions",
                            "test volumes and realisation per test", "regulatory price caps"),
}


def sector_group(sector: str | None, tags: Iterable[str] = ()) -> str | None:
    """The sleeve group for a sector, or None when the sector is not mapped."""
    for tag in tags:
        if (sector, tag) in TAG_GROUP:
            return TAG_GROUP[(sector, tag)]
    return SECTOR_GROUP.get(sector or "")


def sleeves_for_sector(sector: str | None, tags: Iterable[str] = ()) -> SleeveSpec:
    group = sector_group(sector, tags)
    return SECTOR_SLEEVES[group] if group else DEFAULT_SLEEVES


def sleeves_for_profile(profile: Profile, sector: str | None, tags: Iterable[str] = ()) -> SleeveSpec:
    """The sleeves a name is scored on under `profile`: the profile's own, or its sector's with the
    profile's overrides laid over them (unless the sector's group is exempt)."""
    if profile.sleeve_spec is not None:
        return profile.sleeve_spec
    tags = tuple(tags)
    spec = sleeves_for_sector(sector, tags)
    if profile.sleeve_overrides and sector_group(sector, tags) not in profile.override_exempt:
        spec = {**spec, **profile.sleeve_overrides}
    return spec


def _ratio_of(num: object, den: object) -> float | None:
    n, d = _num(num), _num(den)
    return n / d if n is not None and d not in (None, 0.0) else None


def derived_features(statement: Mapping | None) -> dict[str, float | None]:
    """Ratios from one filed statement. `None` whenever a part is missing or a denominator cannot
    support the ratio (negative earnings make 'cash per rupee of profit' meaningless, not zero)."""
    st = statement or {}
    ni, rev, cfo = _num(st.get("net_income")), _num(st.get("revenue")), _num(st.get("cash_flow_ops"))
    # Operating income, not Yahoo's EBIT: EBIT carries interest and investment income. A missing
    # operating income or depreciation leaves EBITDA unmeasured; it never falls back to EBIT.
    op, dep = _num(st.get("operating_income")), _num(st.get("depreciation"))
    ebitda = op + dep if op is not None and dep is not None else None
    if ebitda is not None and ebitda <= 0:
        ebitda = None
    rec = _ratio_of(st.get("receivables"), rev)
    return {
        "roa": _ratio_of(ni, st.get("total_assets")),
        "operating_margin": (_ratio_of(st.get("operating_income"), rev)
                             if rev is not None and rev > 0 else None),
        "gross_margin": _ratio_of(st.get("gross_profit"), rev),
        "asset_turnover": _ratio_of(rev, st.get("total_assets")),
        "cash_conversion": _ratio_of(cfo, ni) if ni is not None and ni > 0 else None,
        "debt_to_ebitda": _ratio_of(st.get("long_term_debt"), ebitda),
        "ocf_to_ebitda": _ratio_of(cfo, ebitda),
        "receivable_days": rec * 365.0 if rec is not None else None,
        "ocf_to_assets": _ratio_of(cfo, st.get("total_assets")),
        "price_to_sales": _ratio_of(st.get("market_cap"), rev) if rev is not None and rev > 0 else None,
    }
