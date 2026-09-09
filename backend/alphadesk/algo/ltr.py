"""Learning to rank (ALGORITHMS.md #14, LambdaMART).

The task is not "what is P(this stock hits target)". It is "of these fifty,
which ten". Those are different problems, and training for the first while
being graded on the second is the mismatch this module removes.

A pointwise classifier spends its capacity where the labels are, which is the
middle of the distribution — most stocks neither soar nor collapse. A ranking
objective spends it where the decision is: on getting the top of the list
right, and it does not care at all whether the bottom forty are ordered
correctly among themselves.

**LambdaMART, specifically.** The lambda gradient weights each pair by how much
swapping it would change NDCG. A pair at ranks 1 and 2 matters enormously; the
identical pair at ranks 40 and 41 barely registers. That weighting is the whole
idea, and it is what a logloss gradient cannot express.

Reported at Sharpe 2.156 against 0.265 for an MLP on cross-sectional equity
ranking — but measured on real data, which ours is not. This ships behind the
same bake-off and promotion ladder as everything else.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from alphadesk.algo.gbdt import BoosterConfig, GradientBoostedTrees, predict_tree

log = logging.getLogger(__name__)

# Only the top of the list is a decision. Ordering the bottom forty correctly
# earns nothing, so the metric stops looking there.
DEFAULT_K = 10

# Below this many names, "ranking" is not a meaningful task.
MIN_GROUP_SIZE = 8


# ===========================================================================
# metrics
# ===========================================================================


def dcg(relevance: np.ndarray, k: int = DEFAULT_K) -> float:
    """Discounted cumulative gain, with the standard 2^rel - 1 gain."""
    top = np.asarray(relevance, dtype=float)[:k]
    if len(top) == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
    return float(np.sum((np.power(2.0, top) - 1.0) * discounts))


def ndcg(scores: np.ndarray, relevance: np.ndarray, k: int = DEFAULT_K) -> float:
    """DCG of our ordering against DCG of the best possible ordering.

    1.0 means we put the best names on top; 0.0 means we could not have done
    worse. Unlike AUC it is dominated by the head of the list, which is the
    only part anyone acts on.
    """
    scores = np.asarray(scores, dtype=float)
    relevance = np.asarray(relevance, dtype=float)
    if len(scores) == 0:
        return 0.0

    ideal = dcg(np.sort(relevance)[::-1], k)
    if ideal <= 0:
        # Nothing was relevant. Any ordering is as good as any other, and
        # calling that a perfect score would flatter a model that learned
        # nothing.
        return float("nan")

    ordered = relevance[np.argsort(-scores, kind="stable")]
    return dcg(ordered, k) / ideal


def mean_ndcg(
    scores: np.ndarray, relevance: np.ndarray, groups: np.ndarray, k: int = DEFAULT_K
) -> float:
    """NDCG averaged across rebalance dates.

    Averaged per group, not pooled: pooling would let one date with many names
    dominate, and each date is one decision regardless of how many candidates
    it had.
    """
    values = []
    for group in np.unique(groups):
        mask = groups == group
        if mask.sum() < 2:
            continue
        value = ndcg(scores[mask], relevance[mask], k)
        if math.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def precision_at_k(
    scores: np.ndarray, relevance: np.ndarray, groups: np.ndarray, k: int = DEFAULT_K
) -> float:
    """Share of our top k that were actually winners.

    The number a user experiences directly: of the ten names on the page, how
    many worked.
    """
    hits, total = 0, 0
    for group in np.unique(groups):
        mask = groups == group
        group_scores, group_relevance = scores[mask], relevance[mask]
        if len(group_scores) < 2:
            continue
        top = np.argsort(-group_scores, kind="stable")[:k]
        hits += int((group_relevance[top] > 0).sum())
        total += len(top)
    return hits / total if total else float("nan")


# ===========================================================================
# labels
# ===========================================================================


def graded_relevance(
    forward_returns: np.ndarray, groups: np.ndarray, grades: int = 4
) -> np.ndarray:
    """Turn returns into graded relevance, per date.

    Graded rather than binary because ranking cares about degree: the best
    stock of the month and the tenth-best are not interchangeable, and a binary
    label says they are.

    Bucketed *within* each date, so a rising market does not label every stock
    relevant and a falling one label nothing. That cross-sectional framing is
    the same reason the factors are sector-neutralised.
    """
    forward_returns = np.asarray(forward_returns, dtype=float)
    out = np.zeros(len(forward_returns), dtype=float)

    for group in np.unique(groups):
        mask = groups == group
        values = forward_returns[mask]
        if len(values) < 2:
            continue

        order = values.argsort()
        ranks = np.empty(len(values), dtype=float)
        ranks[order] = np.arange(len(values), dtype=float)
        # Rank into `grades` buckets: 0 = worst, grades-1 = best.
        out[mask] = np.floor(ranks / len(values) * grades).clip(0, grades - 1)

    return out


# ===========================================================================
# the model
# ===========================================================================


@dataclass
class RankReport:
    trained: bool
    reason: str = ""
    groups: int = 0
    rows: int = 0
    mean_ndcg: float = 0.0
    precision_at_k: float = 0.0
    k: int = DEFAULT_K

    def to_dict(self) -> dict:
        return {
            "trained": self.trained, "reason": self.reason,
            "groups": self.groups, "rows": self.rows,
            "mean_ndcg": round(self.mean_ndcg, 4),
            f"precision_at_{self.k}": round(self.precision_at_k, 4),
        }


class LambdaMART:
    """Gradient boosting on the lambda gradient.

    Reuses the same trees as the pointwise booster; only the gradient changes,
    which is exactly the point of the LambdaMART formulation.
    """

    def __init__(self, config: BoosterConfig | None = None, k: int = DEFAULT_K) -> None:
        self.config = config or BoosterConfig()
        self.k = k
        self.model = GradientBoostedTrees(self.config)
        self.feature_names: list[str] = []
        self.trained = False

    # ------------------------------------------------------------- gradient

    def _lambdas(
        self, scores: np.ndarray, relevance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-document gradient and hessian for one date.

        For every pair where one document is genuinely better than the other,
        the gradient is weighted by |ΔNDCG| — how much swapping them would cost.
        That weighting is what makes the model care about the top of the list
        and ignore the ordering of the tail.
        """
        n = len(scores)
        gradient = np.zeros(n)
        hessian = np.zeros(n)

        ideal = dcg(np.sort(relevance)[::-1], self.k)
        if ideal <= 0:
            return gradient, hessian

        # Current positions, so the discount for each document is known.
        order = np.argsort(-scores, kind="stable")
        position = np.empty(n, dtype=int)
        position[order] = np.arange(n)
        discount = 1.0 / np.log2(position + 2.0)
        gain = np.power(2.0, relevance) - 1.0

        better, worse = np.where(relevance[:, None] > relevance[None, :])
        if len(better) == 0:
            return gradient, hessian

        # |ΔNDCG| from swapping i and j: the gains trade discounts.
        delta = np.abs(
            (gain[better] - gain[worse]) * (discount[better] - discount[worse])
        ) / ideal

        # rho = sigmoid(-(s_i - s_j)); sigma folded into the learning rate.
        difference = scores[better] - scores[worse]
        rho = 1.0 / (1.0 + np.exp(np.clip(difference, -35, 35)))

        lam = rho * delta
        np.add.at(gradient, better, -lam)
        np.add.at(gradient, worse, lam)

        curvature = rho * (1.0 - rho) * delta
        np.add.at(hessian, better, curvature)
        np.add.at(hessian, worse, curvature)

        return gradient, hessian

    # ------------------------------------------------------------------ fit

    def fit(
        self, X: np.ndarray, relevance: np.ndarray, groups: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> RankReport:
        X = np.asarray(X, dtype=float)
        relevance = np.asarray(relevance, dtype=float)
        groups = np.asarray(groups)
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]

        usable = [g for g in np.unique(groups) if (groups == g).sum() >= MIN_GROUP_SIZE]
        if len(usable) < 3:
            return RankReport(
                trained=False, groups=len(usable), rows=len(X),
                reason=(
                    f"{len(usable)} dates with at least {MIN_GROUP_SIZE} candidates. "
                    "Ranking needs several dates to learn an ordering from - with "
                    "fewer it memorises the ones it saw."
                ),
            )

        keep = np.isin(groups, usable)
        X, relevance, groups = X[keep], relevance[keep], groups[keep]

        self.model.feature_names = self.feature_names
        self.model._build_bins(X)
        self.model.base_score = 0.0
        self.model.trees = []

        scores = np.zeros(len(X))

        for _ in range(self.config.n_estimators):
            gradient = np.zeros(len(X))
            hessian = np.zeros(len(X))

            for group in usable:
                mask = groups == group
                g, h = self._lambdas(scores[mask], relevance[mask])
                gradient[mask] = g
                hessian[mask] = h

            if not np.any(hessian > 1e-12):
                break                      # every pair already correctly ordered

            tree = self.model._grow(
                X, gradient, hessian,
                np.arange(len(X)), depth=0,
                rng=np.random.default_rng(self.config.seed + len(self.model.trees)),
            )
            self.model.trees.append(tree)
            scores += self.config.learning_rate * predict_tree(tree, X)

        self.model.best_iteration = len(self.model.trees)
        self.trained = True

        return RankReport(
            trained=True, groups=len(usable), rows=len(X), k=self.k,
            mean_ndcg=mean_ndcg(scores, relevance, groups, self.k),
            precision_at_k=precision_at_k(scores, relevance, groups, self.k),
        )

    # -------------------------------------------------------------- predict

    def predict(self, X: np.ndarray) -> np.ndarray:
        """A ranking score. Ordinal only — not a probability of anything."""
        X = np.asarray(X, dtype=float)
        if not self.trained or len(X) == 0:
            return np.zeros(len(X))
        total = np.zeros(len(X))
        for tree in self.model.trees:
            total += self.config.learning_rate * predict_tree(tree, X)
        return total

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Squashed to [0, 1] so it can share the ranker's interface.

        This is a monotone transform of the ranking score and nothing more.
        It is **not calibrated** and must never be shown to a user as
        "probability of hitting target" — the model was never trained to
        estimate one.
        """
        return 1.0 / (1.0 + np.exp(-np.clip(self.predict(X), -35, 35)))

    def feature_importance(self, kind: str = "gain") -> dict[str, float]:
        return self.model.feature_importance(kind)

    def to_dict(self) -> dict:
        blob = self.model.to_dict()
        blob["implementation"] = "lambdamart"
        blob["k"] = self.k
        return blob


def from_dict(blob: dict) -> LambdaMART:
    from alphadesk.algo import gbdt

    model = LambdaMART(k=blob.get("k", DEFAULT_K))
    model.model = gbdt.from_dict(blob)
    model.feature_names = model.model.feature_names
    model.trained = bool(model.model.trees)
    return model
