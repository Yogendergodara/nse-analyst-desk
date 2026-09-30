"""Stage 2: algorithmic ranking, 50 -> ~15 in under 50ms (spec FR-202, ALG-6).

This is the piece that replaces LLM ranking. A transparent technical score plus
the factor composite, mapped through a calibrated logistic into P(target before
stop), blended with the trained model at whatever weight its promotion stage
allows.

Cold start is deliberate, not a shortcut: training on 30 outcomes would produce
a confident model that has learned nothing, and a model at CHAMPION weight that
has learned nothing is worse than no model at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from alphadesk.algo import mlops
from alphadesk.algo.training import RankerTrainer
from alphadesk.config import settings
from alphadesk.domain.types import FactorScores, IndicatorSet, Pattern, Regime

log = logging.getLogger(__name__)


@dataclass(slots=True)
class RankedCandidate:
    symbol: str
    probability: float          # calibrated P(hits +2R before -1R)
    factor_composite: float
    technical_score: float
    drivers: dict[str, float]
    # Both numbers are kept so a rank can be explained after the fact: which
    # part came from rules you can read, and which from the model.
    factor_probability: float = 0.0
    model_probability: float | None = None
    model_stage: str = "factor_only"
    model_weight: float = 0.0
    # The exact inputs the model would see, None where not measured. Recorded
    # with the recommendation so an outcome can later become a training row.
    features: dict | None = None


# Above this share of unmeasured inputs the model is extrapolating from its
# own medians, not scoring the stock. A policy bound, not a fitted number.
MAX_UNMEASURED_FRACTION = 0.34


class MLRanker:
    """Serves whichever model won the bake-off, at the weight its stage allows.

    The stage gate is the important half. A freshly trained model that beat the
    logistic on historical folds has still never seen a live market; letting it
    take over ranking on the strength of a backtest is the single most common
    way these systems fail. So: shadow first at zero weight, then a third, then
    the whole thing - and only ever blended with the transparent score.
    """

    def __init__(self, model_dir: str | None = None) -> None:
        self.model_dir = model_dir or settings.model_dir
        self.model = None
        self.features: list[str] = []
        self.medians: dict[str, float] = {}
        self.unmeasured_skipped = 0
        self.stage = mlops.Stage.FACTOR_ONLY
        self.weight = 0.0
        self.load_error: str | None = None

    @property
    def available(self) -> bool:
        return self.model is not None

    @property
    def influencing(self) -> bool:
        """Loaded *and* trusted enough to move a ranking."""
        return self.available and self.weight > 0.0

    def load(self) -> bool:
        """Read the champion and its promotion stage from disk.

        Never raises: a missing or corrupt model must degrade to the factor
        score, not take the cycle down with it.
        """
        self.model, self.features, self.load_error = None, [], None
        self.medians, self.unmeasured_skipped = {}, 0
        self.stage, self.weight = mlops.Stage.FACTOR_ONLY, 0.0

        try:
            trainer = RankerTrainer(self.model_dir)
            model = trainer.load_champion()
            if model is None:
                return False

            loop = mlops.MLOpsLoop(self.model_dir)
            self.model = model
            self.features = trainer.champion_features()
            self.medians = trainer.champion_medians()
            self.stage = loop.state.stage
            self.weight = loop.state.blend_weight
            log.info(
                "ranker model loaded: stage=%s weight=%.2f features=%d",
                self.stage, self.weight, len(self.features),
            )
            return True
        except Exception as exc:
            # Degrading loudly beats failing silently, and beats crashing.
            self.load_error = str(exc)
            log.warning("could not load the ranker model (%s) - using factors only", exc)
            return False

    def predict(self, rows: list[dict[str, float | None]]) -> list[float | None]:
        """P(hits +2R before -1R) for each row, in the model's own column order.

        An input that is missing or None was not measured. It is imputed with
        the training median (never 0.0, which is a specific claim), and a row
        with too many such inputs - or any, when the model recorded no medians -
        yields None: "cannot say", and the caller falls back to the factors.
        """
        if not self.available or not rows:
            return []

        out: list[float | None] = [None] * len(rows)
        usable: list[int] = []
        matrix: list[list[float]] = []
        for i, row in enumerate(rows):
            values, unmeasured = [], 0
            for name in self.features:
                v = row.get(name)
                if v is None:
                    unmeasured += 1
                    v = self.medians.get(name)
                values.append(v)
            too_many = unmeasured / max(len(self.features), 1) > MAX_UNMEASURED_FRACTION
            if None in values or too_many:
                self.unmeasured_skipped += 1
                continue
            usable.append(i)
            matrix.append([float(v) for v in values])

        if matrix:
            for i, p in zip(usable, self.model.predict_proba(np.array(matrix, dtype=float))):
                out[i] = float(p)
        return out

    def to_dict(self) -> dict:
        return {
            "available": self.available, "influencing": self.influencing,
            "stage": str(self.stage), "weight": self.weight,
            "features": len(self.features), "error": self.load_error,
            "unmeasured_skipped": self.unmeasured_skipped,
        }


_ML = MLRanker()


def load_model() -> bool:
    """Called at startup and after a retrain."""
    return _ML.load()


def model_state() -> dict:
    return _ML.to_dict()


def _technical_score(ind: IndicatorSet, patterns: list[Pattern]) -> tuple[float, dict[str, float]]:
    """Bounded, interpretable contributions. Every driver is inspectable in the UI."""
    d: dict[str, float] = {}

    if ind.ema200 is None:
        # No 200-day average (a recent listing): neutral, not "below the line" and not "above it".
        d["trend"] = 0.0
        d["ema_stack"] = 0.0
    else:
        d["trend"] = 1.0 if ind.close > ind.ema200 else -1.0
        d["ema_stack"] = 1.0 if ind.ema20 > ind.ema50 > ind.ema200 else 0.0
    d["adx"] = min(1.0, max(0.0, (ind.adx14 - 15) / 25))
    d["macd"] = 1.0 if ind.macd_hist > 0 else -0.5
    d["volume"] = min(1.0, max(0.0, (ind.volume_ratio_20d - 1.0) / 1.5))
    d["rel_strength"] = max(-1.0, min(1.0, ind.rel_strength / 15))
    d["proximity_high"] = (0.0 if ind.dist_from_52w_high is None
                           else max(-1.0, min(1.0, (ind.dist_from_52w_high + 15) / 15)))

    rsi = ind.rsi14
    d["rsi"] = 1.0 if 45 <= rsi <= 68 else (-1.0 if rsi > 78 or rsi < 30 else 0.0)

    bullish = sum(p.confidence for p in patterns if p.direction == "bullish")
    bearish = sum(p.confidence for p in patterns if p.direction == "bearish")
    d["patterns"] = max(-1.5, min(1.5, bullish - bearish))

    weights = {
        "trend": 1.4,
        "ema_stack": 1.0,
        "adx": 1.1,
        "macd": 0.7,
        "volume": 0.9,
        "rel_strength": 1.3,
        "proximity_high": 0.8,
        "rsi": 0.6,
        "patterns": 1.2,
    }
    score = sum(weights[k] * v for k, v in d.items())
    return score, d


_CALIBRATOR = None


def get_calibrator():
    """Process-wide isotonic calibrator (ALG-11)."""
    global _CALIBRATOR
    if _CALIBRATOR is None:
        from alphadesk.algo.advanced import IsotonicCalibrator

        _CALIBRATOR = IsotonicCalibrator()
    return _CALIBRATOR


def fit_calibration(scores, outcomes) -> bool:
    """Refit from measured outcomes. Called by the nightly job."""
    cal = get_calibrator()
    cal.fit(scores, outcomes)
    return cal.fitted


def _calibrate(raw: float) -> float:
    """Map a blended score to a probability.

    Isotonic once outcomes exist, otherwise a logistic whose intercept puts a
    neutral setup near the historical base rate (~0.42) rather than a
    flattering 0.5.
    """
    return float(get_calibrator().predict(raw))


def _features(
    symbol: str, ind: IndicatorSet, fac: FactorScores | None,
    drivers: dict[str, float], regime: Regime,
) -> dict[str, float | None]:
    """Build one serving row using the training feature names.

    Named explicitly rather than passed through as `drivers`: the training rows
    come from `recommendation_outcomes`, and a serving row assembled under
    different names would silently score every stock on zeros.
    """
    return {
        "rsi14": ind.rsi14,
        "macd_hist": ind.macd_hist,
        "close_vs_ema200": None if ind.ema200 is None else (
            (ind.close / ind.ema200 - 1) * 100 if ind.ema200 else 0.0),
        "close_vs_ema50": (ind.close / ind.ema50 - 1) * 100 if ind.ema50 else 0.0,
        "adx14": ind.adx14,
        "volume_ratio_20d": ind.volume_ratio_20d,
        "rel_strength": ind.rel_strength,
        "dist_from_52w_high": ind.dist_from_52w_high,
        "realised_vol": ind.realised_vol,
        "atr_pct": (ind.atr14 / ind.close * 100) if ind.close else 0.0,
        # None = not measured here. `MLRanker.predict` imputes or refuses; a
        # 0.0 would be a specific reading, and factor sleeves of 0.0 mean "average".
        "factor_composite": fac.composite if fac else None,
        # The factor sleeves stand in for the raw fundamentals: they are the
        # sector-neutralised versions of exactly those quantities, and unlike
        # the raw ratios they are on a comparable scale across the universe.
        "pe_rel_sector": fac.value if fac else None,
        "roce": fac.quality if fac else None,
        "debt_equity": fac.low_vol if fac else None,
        "rev_growth": fac.growth if fac else None,
        "sentiment_7d": drivers.get("sentiment"),
        # Not available at this call site. Previously hard-coded 0.0.
        "vix": None,
        "breadth": None,
        "days_to_results": None,
    }


def rank(
    symbols: list[str],
    indicators: dict[str, IndicatorSet],
    factors: dict[str, FactorScores],
    patterns: dict[str, list[Pattern]],
    regime: Regime,
    limit: int = 15,
) -> list[RankedCandidate]:
    out: list[RankedCandidate] = []

    for symbol in symbols:
        ind = indicators.get(symbol)
        if ind is None:
            continue
        tech, drivers = _technical_score(ind, patterns.get(symbol, []))
        fac = factors.get(symbol)
        composite = fac.composite if fac else 0.0

        blended = 0.65 * tech + 0.35 * (composite * 1.5)
        if regime is Regime.RISK_OFF:
            blended -= 0.8
        elif regime is Regime.RISK_ON:
            blended += 0.3

        transparent = _calibrate(blended)
        model_p: float | None = None

        # Built whether or not a model is loaded: without a model there is nothing
        # to serve, but the row is what a future model is trained on.
        features = _features(symbol, ind, fac, drivers, regime)

        if _ML.available:
            try:
                model_p = _ML.predict([features])[0]
            except Exception as exc:      # a bad model must not stop the cycle
                log.warning("ranker model failed on %s (%s) - using factors", symbol, exc)
                model_p = None

        # In SHADOW the model is scored and logged at zero weight, so its live
        # performance can be measured before anyone acts on it.
        weight = _ML.weight if model_p is not None else 0.0
        probability = (1 - weight) * transparent + weight * model_p if weight else transparent

        out.append(
            RankedCandidate(
                symbol=symbol,
                probability=round(probability, 4),
                factor_composite=round(composite, 3),
                technical_score=round(tech, 3),
                drivers={k: round(v, 3) for k, v in drivers.items()},
                factor_probability=round(transparent, 4),
                model_probability=round(model_p, 4) if model_p is not None else None,
                model_stage=str(_ML.stage),
                model_weight=round(weight, 3),
                features=features,
            )
        )

    out.sort(key=lambda c: c.probability, reverse=True)
    return out[:limit]
