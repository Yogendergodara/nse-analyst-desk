"""ML ranker training (spec ALG-6, P6b).

Trains on the platform's own `recommendation_outcomes`. Two properties make the
difference between a useful model and a confident liar:

  * **purged, embargoed walk-forward validation.** Random k-fold on time series
    leaks the future into training and produces spectacular, fictional scores.
  * **champion/challenger promotion.** A new model ships only if it beats the
    incumbent out-of-sample; promotions are logged.

Falls back cleanly: with too few labels, training refuses to run and Stage 2
keeps using the factor composite (a documented cold start, not a silent one).
"""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from alphadesk.algo import gbdt, ltr

log = logging.getLogger(__name__)

# Trees have to earn their opacity. Below this AUC margin the logistic wins
# on the tiebreak, because when a recommendation goes wrong someone has to
# be able to say why it was made.
GBDT_MIN_MARGIN = 0.01

MIN_TRAINING_SAMPLES = 1000        # below this, the factor model is more honest
EMBARGO_FRACTION = 0.01            # gap between train and test, as a share of the set

FEATURES = [
    "rsi14", "macd_hist", "close_vs_ema200", "close_vs_ema50", "adx14",
    "volume_ratio_20d", "rel_strength", "dist_from_52w_high", "realised_vol",
    "atr_pct", "factor_composite", "pe_rel_sector", "roce", "debt_equity",
    "rev_growth", "sentiment_7d", "vix", "breadth", "days_to_results",
]


def dedupe_for_training(outcomes: list[dict]) -> tuple[list[dict], dict]:
    """M-2: keep one label per symbol per non-overlapping horizon window.

    The window is each row's own horizon bucket (1w / 1m ...), in calendar days.
    A row with no symbol or no time cannot be assessed and is KEPT and counted:
    treating "no symbol" as one symbol would collapse the whole dataset, and
    silently deleting what we cannot judge would be its own fabrication.
    """
    import math

    from alphadesk.algo.mlops import deduplicate_overlapping
    from alphadesk.services.scoring import HORIZONS

    assessable: dict[str, list[dict]] = {}
    kept_unassessed: list[dict] = []
    for row in outcomes:
        decided = row.get("decided_at") or row.get("checked_at")
        if not row.get("symbol") or not decided:
            kept_unassessed.append(row)
            continue
        assessable.setdefault(str(row.get("horizon_bucket") or "1m"), []).append(
            {**row, "_decided": decided}
        )

    kept: list[dict] = list(kept_unassessed)
    dropped = 0
    for bucket, rows in assessable.items():
        sessions = HORIZONS.get(bucket, HORIZONS["1m"])
        window = math.ceil(sessions * 7 / 5)          # trading sessions -> calendar days
        survivors, n = deduplicate_overlapping(rows, horizon_days=window, time_key="_decided")
        kept.extend({k: v for k, v in r.items() if k != "_decided"} for r in survivors)
        dropped += n

    return kept, {"dropped": dropped, "unassessed": len(kept_unassessed)}


@dataclass
class TrainingReport:
    trained: bool
    reason: str = ""
    samples: int = 0
    folds: list[dict] = field(default_factory=list)
    mean_auc: float = 0.0
    mean_brier: float = 0.0
    champion_auc: float | None = None
    promoted: bool = False
    feature_importance: dict[str, float] = field(default_factory=dict)
    implementation: str = "logistic"
    model_comparison: dict[str, float] = field(default_factory=dict)
    # The bar this AUC actually had to clear, so a report states the standard
    # rather than only the verdict.
    auc_threshold: float | None = None
    # Models that could not be fitted on this dataset at all. Recorded so an
    # absent candidate is visible rather than silently missing from the table.
    declined: list[str] = field(default_factory=list)
    # M-2: labels removed because they overlapped another on the same symbol, and
    # rows whose overlap could not be assessed (no symbol/time).
    overlap_dropped: int = 0
    overlap_unassessed: int = 0

    def to_dict(self) -> dict:
        return {
            "trained": self.trained, "reason": self.reason, "samples": self.samples,
            "folds": self.folds, "mean_auc": round(self.mean_auc, 4),
            "mean_brier": round(self.mean_brier, 4), "champion_auc": self.champion_auc,
            "promoted": self.promoted,
            "overlap_dropped": self.overlap_dropped,
            "overlap_unassessed": self.overlap_unassessed,
            "feature_importance": {k: round(v, 4) for k, v in self.feature_importance.items()},
        }


def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Rank-based AUC — no sklearn dependency needed for a scalar metric."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    return float((ranks[y_true == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def purged_walk_forward(n: int, folds: int = 4, embargo: float = EMBARGO_FRACTION):
    """Expanding-window splits with an embargo gap (STAT-4 / NFR-404).

    Yields (train_idx, test_idx) where every training index precedes every test
    index, separated by an embargo so adjacent overlapping labels cannot leak.
    """
    gap = max(1, int(n * embargo))
    fold_size = n // (folds + 1)
    if fold_size <= gap:
        return

    for k in range(1, folds + 1):
        train_end = fold_size * k
        test_start = train_end + gap
        test_end = min(test_start + fold_size, n)
        if test_start >= n or test_end - test_start < 10:
            continue
        yield np.arange(0, train_end), np.arange(test_start, test_end)


class LogisticModel:
    """Gradient-descent logistic regression.

    Deliberately dependency-free so the training path is exercised in CI without
    LightGBM installed. `RankerTrainer` swaps in LightGBM when it is available —
    the interface is identical.
    """

    def __init__(self, n_features: int) -> None:
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.mu = np.zeros(n_features)
        self.sigma = np.ones(n_features)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 400, lr: float = 0.1,
            l2: float = 1e-3) -> None:
        self.mu = X.mean(axis=0)
        self.sigma = np.where(X.std(axis=0) < 1e-9, 1.0, X.std(axis=0))
        Z = (X - self.mu) / self.sigma

        n = len(y)
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            error = p - y
            self.w -= lr * ((Z.T @ error) / n + l2 * self.w)
            self.b -= lr * error.mean()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sigma
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))

    def importance(self, names: list[str]) -> dict[str, float]:
        total = np.abs(self.w).sum() or 1.0
        return dict(sorted(
            zip(names, (np.abs(self.w) / total).tolist()), key=lambda kv: -kv[1]
        ))


class RankerTrainer:
    def __init__(self, model_dir: str | pathlib.Path = "models") -> None:
        self.model_dir = pathlib.Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data

    @staticmethod
    def build_dataset(outcomes: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Rows -> (X, y, feature_names), ordered by time (required by the split).

        Missing-value policy (GAPS M-4): a feature absent or `None` for a row
        is imputed with that feature's own median across rows where it *was*
        measured - not `0.0`. `FEATURES` includes fundamentals (`roce`,
        `debt_equity`, `pe_rel_sector`, `rev_growth`) the real adapter
        documents as frequently unmeasured; `0.0` there is not a neutral
        placeholder, it is a specific, fabricated, misleadingly reassuring
        claim (`debt_equity=0` reads as "no debt"). A median keeps that row
        from distorting the model with an invented number, and keeps every
        other row's feature standardisation from being dragged toward zero by
        rows that were never really zero.
        """
        rows = sorted(
            (o for o in outcomes if o.get("features")),
            key=lambda o: str(o.get("checked_at", "")),
        )
        if not rows:
            return np.empty((0, 0)), np.empty(0), []

        names = [f for f in FEATURES if f in rows[0]["features"]]

        medians: dict[str, float] = {}
        for f in names:
            present = [
                float(r["features"][f]) for r in rows if r["features"].get(f) is not None
            ]
            if len(present) < len(rows):
                log.info(
                    "training feature %r missing on %d/%d rows - imputing with the median "
                    "of the %d rows where it was measured",
                    f, len(rows) - len(present), len(rows), len(present),
                )
            medians[f] = float(np.median(present)) if present else 0.0

        X = np.array([
            [
                float(r["features"][f]) if r["features"].get(f) is not None else medians[f]
                for f in names
            ]
            for r in rows
        ])
        y = np.array([1.0 if r.get("hit_target") else 0.0 for r in rows])
        return X, y, names

    @staticmethod
    def decision_dates(outcomes: list[dict]) -> np.ndarray:
        """The date each row was decided on, in the same order as the dataset.

        Ranking needs groups: "of the names considered on this date, which
        should have been on top". A model trained across dates as one flat pile
        is being asked a different question.
        """
        rows = sorted(
            (o for o in outcomes if o.get("features")),
            key=lambda o: str(o.get("checked_at", "")),
        )
        return np.array([str(r.get("checked_at", ""))[:10] for r in rows])

    @staticmethod
    def forward_scores(outcomes: list[dict]) -> np.ndarray:
        """A continuous outcome for graded relevance.

        The binary `hit_target` label throws away the difference between the
        best name of the month and a marginal one, which is precisely what a
        ranker needs to learn.
        """
        rows = sorted(
            (o for o in outcomes if o.get("features")),
            key=lambda o: str(o.get("checked_at", "")),
        )
        return np.array([
            float(
                r.get("cost_adjusted_return")
                if r.get("cost_adjusted_return") is not None
                else (1.0 if r.get("hit_target") else -1.0)
            )
            for r in rows
        ])

    # ------------------------------------------------------------------ train

    def train(self, outcomes: list[dict]) -> TrainingReport:
        # M-2: count effective samples, not overlapping copies of the same call.
        outcomes, overlap = dedupe_for_training(outcomes)
        if overlap["dropped"]:
            log.info("dropped %d overlapping labels before training", overlap["dropped"])
        X, y, names = self.build_dataset(outcomes)

        if len(y) < MIN_TRAINING_SAMPLES:
            return TrainingReport(
                trained=False, samples=len(y), overlap_dropped=overlap["dropped"],
                overlap_unassessed=overlap["unassessed"],
                reason=(
                    f"{len(y)} labelled outcomes after removing {overlap['dropped']} "
                    f"overlapping, need {MIN_TRAINING_SAMPLES}. "
                    "Stage 2 continues on the factor composite - training here would "
                    "produce a confident model that has learned nothing."
                ),
            )
        if len(set(y.tolist())) < 2:
            return TrainingReport(trained=False, samples=len(y),
                                  reason="only one outcome class present")

        groups = self.decision_dates(outcomes)
        forward = self.forward_scores(outcomes)

        fold_reports: list[dict] = []
        per_fold: list[dict[str, tuple[float, float]]] = []
        scores = {
            kind: {"auc": [], "brier": []}
            for kind in ("logistic", "gbdt", "lambdamart")
        }

        for i, (train_idx, test_idx) in enumerate(purged_walk_forward(len(y))):
            fold: dict = {"fold": i + 1, "train": len(train_idx), "test": len(test_idx)}
            fitted: dict[str, tuple[float, float]] = {}

            for kind in ("logistic", "gbdt", "lambdamart"):
                model = self._fit(
                    kind, X[train_idx], y[train_idx], names,
                    groups=groups[train_idx], forward=forward[train_idx],
                )
                if model is None:
                    continue
                p = np.asarray(model.predict_proba(X[test_idx]), dtype=float)
                fitted[kind] = (
                    auc(y[test_idx], p), float(np.mean((p - y[test_idx]) ** 2))
                )

                # NDCG@10 alongside AUC. The product picks a top ten, so this
                # is closer to the real objective - and LambdaMART optimises it
                # directly, so judging it on AUC alone grades it on a metric it
                # was not trained for. Reported, not yet used to promote: the
                # champion history is in AUC, and switching the criterion on
                # synthetic data would be changing the rules to suit a result.
                fold[f"{kind}_ndcg10"] = round(
                    ltr.mean_ndcg(
                        p,
                        ltr.graded_relevance(forward[test_idx], groups[test_idx]),
                        groups[test_idx],
                    ),
                    4,
                )

            for kind, (fold_auc, fold_brier) in fitted.items():
                fold[f"{kind}_auc"] = round(fold_auc, 4)
                fold[f"{kind}_brier"] = round(fold_brier, 4)

            per_fold.append(fitted)
            fold_reports.append(fold)

        if not fold_reports:
            return TrainingReport(trained=False, samples=len(y),
                                  reason="not enough history for a purged split")

        # ---- who is even a candidate?
        #
        # A model that never fitted is not in the running, and must not
        # disqualify the ones that were. LambdaMART on outcomes with one name
        # per date is the case: it correctly declines, and under the old rule
        # that silently collapsed the whole comparison to the logistic.
        eligible = {
            kind for kind in ("logistic", "gbdt", "lambdamart")
            if any(kind in fitted for fitted in per_fold)
        }
        declined = {"logistic", "gbdt", "lambdamart"} - eligible

        # ---- which folds compare them fairly?
        #
        # Every eligible model must have run on the fold. The early folds of a
        # walk-forward are too short to grow trees on, and averaging the
        # logistic over five folds against the booster over the easier last
        # three is not a comparison - it is a fold selection dressed up as one.
        for fold, fitted in zip(fold_reports, per_fold):
            comparable = eligible.issubset(fitted)
            fold["comparable"] = comparable
            if comparable:
                for kind in eligible:
                    fold_auc, fold_brier = fitted[kind]
                    scores[kind]["auc"].append(fold_auc)
                    scores[kind]["brier"].append(fold_brier)
            elif fitted:
                fold["note"] = (
                    "not every eligible model could be fitted here - excluded "
                    f"from the bake-off (missing: {sorted(eligible - set(fitted))})"
                )

        # No fold could run both. Ship the logistic scored on its own folds
        # rather than declaring a winner of a one-horse race.
        if not scores["logistic"]["auc"]:
            solo = [
                (f.get("logistic_auc"), f.get("logistic_brier")) for f in fold_reports
                if f.get("logistic_auc") is not None
            ]
            if not solo:
                return TrainingReport(trained=False, samples=len(y),
                                      reason="no fold produced a usable model")
            scores["logistic"]["auc"] = [a for a, _ in solo]
            scores["logistic"]["brier"] = [b for _, b in solo]

        # The bake-off. Trees usually win on tabular features with interactions,
        # but "usually" is not evidence about this dataset - the folds are.
        candidates = {
            kind: float(np.mean(v["auc"])) for kind, v in scores.items() if v["auc"]
        }
        winner = max(candidates, key=candidates.get)
        margin = candidates[winner] - min(candidates.values())

        # A hair's-breadth win does not justify the harder-to-explain model.
        if winner in ("gbdt", "lambdamart") and margin < GBDT_MIN_MARGIN:
            log.info(
                "gbdt led by only %.4f AUC - keeping the logistic, which is "
                "easier to reason about when a call goes wrong", margin,
            )
            winner = "logistic"

        # The winner is refitted on the whole dataset. `groups` and `forward`
        # have to travel with it: without them LambdaMART declines and the
        # refit silently returns None, which then crashes on `importance`.
        final = self._fit(winner, X, y, names, groups=groups, forward=forward)

        if final is None:
            # A model can win the fold comparison and still be unfittable on the
            # full set. Falling back is honest; shipping nothing is not.
            log.warning(
                "%s won the comparison but could not be refitted on the full "
                "dataset - falling back to the logistic", winner,
            )
            winner = "logistic"
            final = self._fit("logistic", X, y, names)

        report = TrainingReport(
            trained=True, samples=len(y), folds=fold_reports,
            mean_auc=candidates[winner],
            mean_brier=float(np.mean(scores[winner]["brier"])),
            feature_importance=self._importance(final, names),
        )
        report.overlap_dropped = overlap["dropped"]
        report.overlap_unassessed = overlap["unassessed"]
        report.implementation = winner
        report.model_comparison = {k: round(v, 4) for k, v in candidates.items()}
        report.declined = sorted(declined)
        medians = dict(zip(names, np.median(X, axis=0).tolist())) if len(X) else {}
        report.promoted = self._maybe_promote(final, names, report, y, medians)
        return report

    # ------------------------------------------------------------ bake-off

    def _fit(
        self, kind: str, X: np.ndarray, y: np.ndarray, names: list[str],
        groups: np.ndarray | None = None, forward: np.ndarray | None = None,
    ):
        """One interface, three implementations. Returns None if this fold
        cannot support the model rather than fitting something meaningless."""
        if kind == "logistic":
            model = LogisticModel(X.shape[1])
            model.fit(X, y)
            return model

        if len(y) < gbdt.MIN_ROWS_FOR_TREES:
            return None

        if kind == "gbdt":
            booster = gbdt.build_ranker()
            booster.fit(X, y, feature_names=names)
            return booster

        if kind == "lambdamart":
            if groups is None or forward is None:
                return None
            relevance = ltr.graded_relevance(forward, groups)
            model = ltr.LambdaMART()
            report = model.fit(X, relevance, groups, feature_names=names)
            if not report.trained:
                log.info("lambdamart declined this fold: %s", report.reason)
                return None
            return model

        raise ValueError(f"unknown model kind {kind!r}")

    @staticmethod
    def _importance(model, names: list[str]) -> dict[str, float]:
        if hasattr(model, "feature_importance"):
            return model.feature_importance()
        return model.importance(names)

    # ------------------------------------------------------ champion/challenger

    def _maybe_promote(self, model, names: list[str],
                       report: TrainingReport,
                       y: np.ndarray | None = None,
                       medians: dict[str, float] | None = None) -> bool:
        champion_path = self.model_dir / "champion.json"
        champion_auc = None
        if champion_path.exists():
            champion_auc = json.loads(champion_path.read_text()).get("mean_auc")
        report.champion_auc = champion_auc

        # `mlops` imports this module, so the significance test is imported
        # here rather than at module scope.
        from alphadesk.algo.mlops import AUC_FLOOR, auc_beats_chance

        # A model that cannot beat a coin flip out-of-sample never ships.
        #
        # A fixed 0.52 floor is not that test. How far an AUC has to sit above
        # 0.5 to be meaningful depends on the sample: on 1,200 rows of pure
        # noise a model can reach 0.525 and clear a fixed floor, which is
        # exactly what happened here. The Hanley-McNeil standard error scales
        # the bar with the data instead.
        if y is not None and len(y):
            positives = int(np.sum(y == 1))
            negatives = int(len(y) - positives)
            passes, threshold = auc_beats_chance(report.mean_auc, positives, negatives)
            report.auc_threshold = threshold
            if not passes:
                log.info(
                    "challenger AUC %.4f does not clear the %.4f significance bar "
                    "for %d/%d outcomes", report.mean_auc, threshold, positives, negatives,
                )
                return False
        elif report.mean_auc <= AUC_FLOOR:
            log.info("challenger AUC %.3f is not better than chance", report.mean_auc)
            return False
        if champion_auc is not None and report.mean_auc <= champion_auc:
            log.info("challenger %.3f did not beat champion %.3f", report.mean_auc, champion_auc)
            return False

        blob = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "implementation": report.implementation,
            "features": names,
            # What serving imputes for an input it could not measure. Persisted
            # with the model because it is a property of the training data.
            "feature_medians": medians or {},
            "mean_auc": report.mean_auc,
            "mean_brier": report.mean_brier,
            "model_comparison": report.model_comparison,
            "samples": report.samples,
        }
        if report.implementation in ("gbdt", "lambdamart"):
            if not hasattr(model, "to_dict"):
                log.warning(
                    "the winning booster cannot be serialised - not promoting. A "
                    "model that cannot be reloaded cannot be audited or rolled back."
                )
                return False
            blob["booster"] = model.to_dict()
        else:
            blob.update({
                "weights": model.w.tolist(), "bias": model.b,
                "mu": model.mu.tolist(), "sigma": model.sigma.tolist(),
            })
        champion_path.write_text(json.dumps(blob, indent=2))
        log.info("promoted challenger: AUC %.3f (was %s)", report.mean_auc, champion_auc)
        return True

    # ------------------------------------------------------------------ serve

    def load_champion(self):
        """Whichever model won the bake-off, restored with its feature order.

        The feature order matters more than it looks: serving a model columns in
        a different order than it was trained on produces confident nonsense
        rather than an error.
        """
        path = self.model_dir / "champion.json"
        if not path.exists():
            return None

        blob = json.loads(path.read_text())
        implementation = blob.get("implementation")
        if implementation == "lambdamart":
            return ltr.from_dict(blob["booster"])
        if implementation == "gbdt":
            return gbdt.from_dict(blob["booster"])

        model = LogisticModel(len(blob["features"]))
        model.w = np.array(blob["weights"])
        model.b = blob["bias"]
        model.mu = np.array(blob["mu"])
        model.sigma = np.array(blob["sigma"])
        return model

    def champion_medians(self) -> dict[str, float]:
        path = self.model_dir / "champion.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text()).get("feature_medians", {})

    def champion_features(self) -> list[str]:
        path = self.model_dir / "champion.json"
        if not path.exists():
            return []
        return json.loads(path.read_text()).get("features", [])
