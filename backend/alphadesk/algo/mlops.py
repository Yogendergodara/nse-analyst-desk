"""Drift detection and automatic retraining (GAPS §8.3, §8.4, M-2 … M-9).

Prediction → outcome → evaluation already existed and was tested. What did not
exist was the loop closing itself: drift was never detected, retraining was a
person typing `alphadesk nightly`, and a newly trained model went straight to
production with nothing between.

Implemented here:

  M-2   overlapping-label handling — a 1-month horizon overlaps the next call
        on the same symbol, and counting both as independent inflates the
        sample and understates the error
  M-3   class imbalance
  M-4   feature missing-value policy
  M-5   dataset and model versioning
  M-9   a data-quality gate that refuses to train on rubbish
  8.3   AUC/Brier drift, PSI feature drift, retrain triggers, safe fallback
  8.4   the promotion ladder: factor-only → shadow → candidate → champion
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import pathlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import StrEnum

import numpy as np

from alphadesk.algo.training import MIN_TRAINING_SAMPLES, RankerTrainer, auc

log = logging.getLogger(__name__)

# Drift thresholds. Crossing one is a trigger, not a verdict.
AUC_FLOOR = 0.52                # at or below this the model is a coin flip
AUC_DROP_TRIGGER = 0.05         # a fall this large from the champion's own baseline
BRIER_RISE_TRIGGER = 0.05
PSI_WARN = 0.10                 # conventional: 0.1 moderate, 0.25 severe
PSI_TRIGGER = 0.25
MIN_EVAL_SAMPLES = 100
SHADOW_MIN_SAMPLES = 200


class Stage(StrEnum):
    """8.4: nothing goes straight to production."""

    FACTOR_ONLY = "factor_only"   # no model; the documented cold start
    SHADOW = "shadow"             # scored and logged, never used
    CANDIDATE = "candidate"       # blended at a reduced weight
    CHAMPION = "champion"         # primary ranker


STAGE_WEIGHT = {
    Stage.FACTOR_ONLY: 0.0,
    Stage.SHADOW: 0.0,
    Stage.CANDIDATE: 0.35,
    Stage.CHAMPION: 1.0,
}


# ===========================================================================
# M-2: overlapping labels
# ===========================================================================


def deduplicate_overlapping(
    rows: list[dict], horizon_days: int = 21, symbol_key: str = "symbol",
    time_key: str = "created_at",
) -> tuple[list[dict], int]:
    """Keep one label per symbol per non-overlapping window.

    Two calls on the same symbol three days apart with a one-month horizon share
    almost all of their outcome path. Treating them as independent observations
    inflates the effective sample size and makes every confidence interval too
    narrow.
    """
    def _ts(row: dict) -> datetime:
        value = row.get(time_key)
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))

    ordered = sorted((r for r in rows if r.get(time_key)), key=_ts)
    kept: list[dict] = []
    last_kept: dict[str, datetime] = {}
    dropped = 0

    for row in ordered:
        symbol = row.get(symbol_key, "")
        stamp = _ts(row)
        previous = last_kept.get(symbol)
        if previous is not None and (stamp - previous) < timedelta(days=horizon_days):
            dropped += 1
            continue
        kept.append(row)
        last_kept[symbol] = stamp

    if dropped:
        log.info("dropped %d overlapping labels (horizon %dd)", dropped, horizon_days)
    return kept, dropped


# ===========================================================================
# M-3 / M-4: dataset hygiene
# ===========================================================================


@dataclass
class DatasetReport:
    rows: int
    positives: int
    features: list[str]
    missing_rate: dict[str, float]
    imbalance: float
    overlapping_dropped: int = 0
    version: str = ""
    problems: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return not self.problems and self.rows >= MIN_TRAINING_SAMPLES

    def to_dict(self) -> dict:
        return {
            "rows": self.rows, "positives": self.positives, "version": self.version,
            "imbalance": round(self.imbalance, 4),
            "overlapping_dropped": self.overlapping_dropped,
            "worst_missing": (
                max(self.missing_rate.items(), key=lambda kv: kv[1])
                if self.missing_rate else None
            ),
            "problems": self.problems, "usable": self.usable,
        }


def dataset_version(rows: list[dict]) -> str:
    """M-5: a content hash, so a model always names the data it learned from."""
    digest = hashlib.sha256()
    for row in rows[:5000]:
        digest.update(json.dumps(row.get("features", {}), sort_keys=True,
                                 default=str).encode())
        digest.update(str(row.get("hit_target")).encode())
    return f"ds-{len(rows)}-{digest.hexdigest()[:12]}"


def audit_dataset(rows: list[dict], max_missing: float = 0.30,
                  min_minority: float = 0.05) -> DatasetReport:
    """M-9: refuse to train on data that cannot support a model."""
    problems: list[str] = []

    labelled = [r for r in rows if r.get("features")]
    if not labelled:
        return DatasetReport(0, 0, [], {}, 0.0, problems=["no labelled rows"])

    features = sorted({k for r in labelled for k in r["features"]})
    missing_rate = {
        name: round(
            sum(1 for r in labelled if r["features"].get(name) is None) / len(labelled), 4
        )
        for name in features
    }

    for name, rate in missing_rate.items():
        if rate > max_missing:
            problems.append(f"feature '{name}' is {rate:.0%} missing")

    positives = sum(1 for r in labelled if r.get("hit_target"))
    minority = min(positives, len(labelled) - positives) / len(labelled)
    if minority < min_minority:
        problems.append(
            f"class imbalance too extreme: minority class is {minority:.1%}"
        )

    if len(labelled) < MIN_TRAINING_SAMPLES:
        problems.append(
            f"{len(labelled)} rows, need {MIN_TRAINING_SAMPLES}"
        )

    return DatasetReport(
        rows=len(labelled), positives=positives, features=features,
        missing_rate=missing_rate, imbalance=round(minority, 4),
        version=dataset_version(labelled), problems=problems,
    )


def impute(rows: list[dict], strategy: str = "median") -> tuple[list[dict], dict[str, float]]:
    """M-4: one documented policy, applied identically in training and serving.

    Silently defaulting a missing feature to zero teaches the model that
    'unknown' means 'exactly average', which is rarely true and never stated.
    """
    labelled = [r for r in rows if r.get("features")]
    if not labelled:
        return rows, {}

    features = sorted({k for r in labelled for k in r["features"]})
    fills: dict[str, float] = {}
    for name in features:
        values = [
            float(r["features"][name]) for r in labelled
            if r["features"].get(name) is not None
        ]
        if not values:
            fills[name] = 0.0
        elif strategy == "median":
            fills[name] = float(np.median(values))
        else:
            fills[name] = float(np.mean(values))

    filled = []
    for row in labelled:
        merged = dict(row)
        merged["features"] = {
            name: (
                float(row["features"][name])
                if row["features"].get(name) is not None
                else fills[name]
            )
            for name in features
        }
        filled.append(merged)
    return filled, fills


def class_weights(rows: list[dict]) -> dict[int, float]:
    """M-3: reweight so the minority class is not simply ignored."""
    positives = sum(1 for r in rows if r.get("hit_target"))
    negatives = len(rows) - positives
    if not positives or not negatives:
        return {0: 1.0, 1: 1.0}
    total = positives + negatives
    return {0: round(total / (2 * negatives), 4), 1: round(total / (2 * positives), 4)}


# ===========================================================================
# 8.3: drift
# ===========================================================================


def auc_null_standard_error(n_positive: int, n_negative: int) -> float:
    """Standard error of AUC under the null hypothesis of no discrimination.

    Hanley-McNeil approximation. Needed because a fixed AUC floor cannot tell
    skill from sampling noise: on 1,400 rows a pure-noise model routinely scores
    0.53, which sails past a 0.52 threshold.
    """
    if n_positive < 1 or n_negative < 1:
        return 0.5
    return math.sqrt((n_positive + n_negative + 1) / (12.0 * n_positive * n_negative))


def auc_beats_chance(auc_value: float, n_positive: int, n_negative: int,
                     z: float = 2.0) -> tuple[bool, float]:
    """Is this AUC distinguishable from chance at roughly 95% one-sided?

    Returns (passes, threshold) so callers can report the bar, not just the
    verdict.
    """
    threshold = max(AUC_FLOOR, 0.5 + z * auc_null_standard_error(n_positive, n_negative))
    return auc_value > threshold, round(threshold, 4)


def population_stability_index(expected: np.ndarray, actual: np.ndarray,
                               bins: int = 10) -> float:
    """PSI over a feature's distribution.

    The model does not have to get worse for the world to have moved. PSI
    catches the shift before the accuracy does.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) < 20 or len(actual) < 20:
        return 0.0

    edges = np.percentile(expected, np.linspace(0, 100, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf

    psi = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        e = max(((expected > lo) & (expected <= hi)).mean(), 1e-4)
        a = max(((actual > lo) & (actual <= hi)).mean(), 1e-4)
        psi += (a - e) * math.log(a / e)
    return float(round(psi, 4))


@dataclass
class DriftReport:
    checked_at: datetime
    samples: int
    auc: float | None = None
    baseline_auc: float | None = None
    brier: float | None = None
    baseline_brier: float | None = None
    feature_psi: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    # Too few samples to judge. The reason is still stated, but a refusal is not
    # drift - treating it as drift triggered retrains on "not enough data".
    insufficient: bool = False

    @property
    def drifted(self) -> bool:
        return bool(self.reasons) and not self.insufficient

    @property
    def severity(self) -> str:
        if not self.reasons or self.insufficient:
            return "none"
        if any("below chance" in r or "severe" in r for r in self.reasons):
            return "severe"
        return "moderate"

    def to_dict(self) -> dict:
        return {
            "checked_at": self.checked_at.isoformat(), "samples": self.samples,
            "auc": self.auc, "baseline_auc": self.baseline_auc,
            "brier": self.brier, "baseline_brier": self.baseline_brier,
            "worst_psi": max(self.feature_psi.items(), key=lambda kv: kv[1])
            if self.feature_psi else None,
            "drifted": self.drifted, "severity": self.severity, "reasons": self.reasons,
        }


def detect_drift(
    predictions: list[float], outcomes: list[bool],
    baseline_auc: float | None = None, baseline_brier: float | None = None,
    training_features: dict[str, list[float]] | None = None,
    live_features: dict[str, list[float]] | None = None,
) -> DriftReport:
    now = datetime.now(timezone.utc)
    report = DriftReport(checked_at=now, samples=len(predictions),
                         baseline_auc=baseline_auc, baseline_brier=baseline_brier)

    if len(predictions) < MIN_EVAL_SAMPLES:
        report.insufficient = True
        report.reasons.append(
            f"only {len(predictions)} samples - below the {MIN_EVAL_SAMPLES} "
            "needed to judge drift"
        )
        return report

    y = np.array([1.0 if o else 0.0 for o in outcomes])
    p = np.array(predictions, dtype=float)

    report.auc = round(auc(y, p), 4)
    report.brier = round(float(np.mean((p - y) ** 2)), 4)

    positives = int(y.sum())
    passes, threshold = auc_beats_chance(report.auc, positives, len(y) - positives)
    if not passes:
        report.reasons.append(
            f"AUC {report.auc} does not clear {threshold} - below chance at this "
            "sample size, the model has stopped discriminating"
        )
    if baseline_auc and (baseline_auc - report.auc) >= AUC_DROP_TRIGGER:
        report.reasons.append(
            f"AUC fell {baseline_auc - report.auc:.3f} from its {baseline_auc} baseline"
        )
    if baseline_brier and (report.brier - baseline_brier) >= BRIER_RISE_TRIGGER:
        report.reasons.append(
            f"Brier rose {report.brier - baseline_brier:.3f} - confidence is miscalibrated"
        )

    if training_features and live_features:
        for name, reference in training_features.items():
            if name not in live_features:
                continue
            psi = population_stability_index(np.array(reference),
                                             np.array(live_features[name]))
            report.feature_psi[name] = psi
            if psi >= PSI_TRIGGER:
                report.reasons.append(f"severe feature drift in '{name}' (PSI {psi})")
            elif psi >= PSI_WARN:
                report.reasons.append(f"feature drift in '{name}' (PSI {psi})")

    return report


# ===========================================================================
# The loop
# ===========================================================================


@dataclass
class ModelState:
    stage: Stage = Stage.FACTOR_ONLY
    version: str = ""
    dataset_version: str = ""
    trained_at: datetime | None = None
    baseline_auc: float | None = None
    baseline_brier: float | None = None
    shadow_samples: int = 0
    shadow_auc: float | None = None
    history: list[dict] = field(default_factory=list)

    @property
    def blend_weight(self) -> float:
        return STAGE_WEIGHT[self.stage]

    def record(self, event: str, **detail) -> None:
        self.history.append({
            "at": datetime.now(timezone.utc).isoformat(), "event": event,
            "stage": self.stage.value, **detail,
        })

    def to_dict(self) -> dict:
        return {
            "stage": self.stage.value, "blend_weight": self.blend_weight,
            "version": self.version, "dataset_version": self.dataset_version,
            "trained_at": self.trained_at.isoformat() if self.trained_at else None,
            "baseline_auc": self.baseline_auc, "shadow_samples": self.shadow_samples,
            "shadow_auc": self.shadow_auc, "history": self.history[-10:],
        }


class MLOpsLoop:
    """Closes the loop: evaluate, detect drift, retrain, promote or roll back."""

    def __init__(self, model_dir: str | pathlib.Path = "models") -> None:
        self.trainer = RankerTrainer(model_dir)
        self.state = ModelState()
        self.state_path = pathlib.Path(model_dir) / "state.json"
        self._load_state()

    # ------------------------------------------------------------------ state

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            blob = json.loads(self.state_path.read_text())
            self.state.stage = Stage(blob.get("stage", "factor_only"))
            self.state.version = blob.get("version", "")
            trained_at = blob.get("trained_at")
            if trained_at:
                self.state.trained_at = datetime.fromisoformat(str(trained_at))
            self.state.shadow_auc = blob.get("shadow_auc")
            self.state.dataset_version = blob.get("dataset_version", "")
            self.state.baseline_auc = blob.get("baseline_auc")
            self.state.baseline_brier = blob.get("baseline_brier")
            self.state.shadow_samples = blob.get("shadow_samples", 0)
            self.state.history = blob.get("history", [])
        except Exception as exc:
            log.warning("could not read model state (%s) - starting cold", exc)

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state.to_dict(), indent=2, default=str))

    # ------------------------------------------------------------------ cycle

    def evaluate(self, predictions: list[float], outcomes: list[bool],
                 live_features: dict[str, list[float]] | None = None,
                 training_features: dict[str, list[float]] | None = None) -> DriftReport:
        report = detect_drift(
            predictions, outcomes, self.state.baseline_auc, self.state.baseline_brier,
            training_features, live_features,
        )
        if report.drifted:
            self.state.record("drift_detected", severity=report.severity,
                              reasons=report.reasons[:3])
            self._save_state()
        return report

    def should_retrain(self, report: DriftReport, rows_available: int,
                       last_trained: datetime | None = None,
                       now: datetime | None = None) -> tuple[bool, str]:
        if self.state.stage is Stage.FACTOR_ONLY and rows_available >= MIN_TRAINING_SAMPLES:
            return True, "enough labelled outcomes exist to leave the cold start"
        if report.severity == "severe":
            return True, f"severe drift: {report.reasons[0]}"
        if report.drifted and rows_available >= MIN_TRAINING_SAMPLES:
            return True, f"drift detected: {report.reasons[0]}"
        if last_trained and (now or datetime.now(timezone.utc)) - last_trained > timedelta(days=30):
            return True, "scheduled monthly refresh"
        return False, "no trigger met"

    def run(self, rows: list[dict], horizon_days: int = 21) -> dict:
        """One full pass: audit, dedupe, impute, train, decide promotion."""
        deduped, dropped = deduplicate_overlapping(rows, horizon_days)
        filled, fills = impute(deduped)
        audit = audit_dataset(filled)
        audit.overlapping_dropped = dropped

        if not audit.usable:
            self.state.record("training_skipped", reasons=audit.problems[:3])
            self._save_state()
            return {
                "trained": False, "reason": "; ".join(audit.problems),
                "dataset": audit.to_dict(),
                "stage": self.state.stage.value,
                "fallback": (
                    "Stage 2 continues on the factor composite - a model trained on "
                    "this data would be confidently wrong"
                ),
            }

        report = self.trainer.train(filled)
        if not report.trained:
            self.state.record("training_failed", reason=report.reason)
            self._save_state()
            return {"trained": False, "reason": report.reason,
                    "dataset": audit.to_dict(), "stage": self.state.stage.value}

        previous_stage = self.state.stage
        self.state.dataset_version = audit.version
        self.state.trained_at = datetime.now(timezone.utc)
        self.state.version = f"m-{audit.version[-8:]}-{report.mean_auc:.3f}"

        promotion = self._decide_stage(
            report.mean_auc, report.promoted,
            n_positive=audit.positives, n_negative=audit.rows - audit.positives,
        )
        self.state.record("trained", auc=round(report.mean_auc, 4),
                          dataset=audit.version, from_stage=previous_stage.value,
                          to_stage=self.state.stage.value)
        self._save_state()

        return {
            "trained": True,
            "dataset": audit.to_dict(),
            "imputation": {"strategy": "median", "filled_features": len(fills)},
            "class_weights": class_weights(filled),
            "training": report.to_dict(),
            "stage": self.state.stage.value,
            "blend_weight": self.state.blend_weight,
            "promotion": promotion,
        }

    def _decide_stage(self, mean_auc: float, beat_champion: bool,
                      n_positive: int = 0, n_negative: int = 0) -> str:
        """8.4: one rung at a time, and never straight to champion."""
        passes, threshold = auc_beats_chance(mean_auc, n_positive, n_negative)
        if not passes:
            self.state.stage = Stage.FACTOR_ONLY
            self.state.baseline_auc = None
            return (
                f"held at factor-only: AUC {mean_auc:.4f} does not clear {threshold} - "
                "indistinguishable from chance at this sample size"
            )

        if self.state.stage is Stage.FACTOR_ONLY:
            self.state.stage = Stage.SHADOW
            self.state.shadow_samples = 0
            self.state.baseline_auc = round(mean_auc, 4)
            return "promoted to shadow: scored and logged, not used for ranking"

        if self.state.stage is Stage.SHADOW:
            if self.state.shadow_samples < SHADOW_MIN_SAMPLES:
                return (
                    f"held in shadow: {self.state.shadow_samples} of "
                    f"{SHADOW_MIN_SAMPLES} live observations"
                )
            self.state.stage = Stage.CANDIDATE
            self.state.baseline_auc = round(mean_auc, 4)
            return "promoted to candidate: blended at reduced weight"

        if self.state.stage is Stage.CANDIDATE and beat_champion:
            self.state.stage = Stage.CHAMPION
            self.state.baseline_auc = round(mean_auc, 4)
            return "promoted to champion: now the primary ranker"

        return f"held at {self.state.stage.value}"

    def observe_shadow(self, predictions: list[float], outcomes: list[bool]) -> dict:
        """Score the shadow model on live data without letting it decide anything."""
        if self.state.stage is not Stage.SHADOW:
            return {"stage": self.state.stage.value, "note": "not in shadow mode"}

        self.state.shadow_samples += len(predictions)
        if len(predictions) >= MIN_EVAL_SAMPLES:
            y = np.array([1.0 if o else 0.0 for o in outcomes])
            self.state.shadow_auc = round(auc(y, np.array(predictions)), 4)
        self._save_state()
        return {
            "stage": "shadow", "observed": self.state.shadow_samples,
            "needed": SHADOW_MIN_SAMPLES, "shadow_auc": self.state.shadow_auc,
        }

    def rollback(self, reason: str) -> dict:
        """A model that has gone bad must be demotable without a deploy."""
        previous = self.state.stage
        order = [Stage.FACTOR_ONLY, Stage.SHADOW, Stage.CANDIDATE, Stage.CHAMPION]
        index = max(0, order.index(previous) - 1)
        self.state.stage = order[index]
        self.state.record("rollback", reason=reason, from_stage=previous.value,
                          to_stage=self.state.stage.value)
        self._save_state()
        log.warning("model rolled back from %s to %s: %s",
                    previous.value, self.state.stage.value, reason)
        return {"from": previous.value, "to": self.state.stage.value, "reason": reason}
