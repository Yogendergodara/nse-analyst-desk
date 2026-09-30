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
from typing import Callable, Mapping

import numpy as np

from alphadesk.algo.ic import _rank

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


@dataclass(frozen=True)
class Profile:
    id: str
    weights: dict[str, float]                 # sleeve -> weight, sums to 1
    source: str                               # where the weights come from: a rule, a paper, a prior
    order_by: str = "profile_score"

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

    def trace_lines(self) -> str:
        lines = [f"{d['feature']} dropped: measured for {d['measured']} of {d['of']}"
                 for d in self.dropped_features]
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
            dropped.append({"feature": fid, "measured": len(measured), "of": len(where)})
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
        scores[s] = SymbolScore(s, float(value), True, sleeve_scores, used, total_sleeves, flag)

    # Rule 9.
    ranked = [s for s in symbols if scores[s].ranked]

    def key(symbol: str) -> tuple[float, float, str]:
        amihud = illiquidity.get(symbol)
        return (-scores[symbol].score, float(amihud) if _finite(amihud) else math.inf, symbol)

    order = sorted(ranked, key=key)
    method = "z" if methods == {"z"} else "percentile" if methods <= {"percentile"} else "mixed"
    return ProfileResult(
        profile_id=profile.id, scores=scores, order=order,
        unranked=[s for s in symbols if not scores[s].ranked], dropped_features=dropped,
        method=method if methods else "z", sector_neutral=neutral, sleeve_weights=sleeve_weights,
        regime=multipliers if regime else {})
