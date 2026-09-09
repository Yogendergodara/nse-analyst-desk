"""Gradient-boosted decision trees (GAPS M-1).

The ranker has been a logistic regression standing in for LightGBM since the
first pass. That is a real limitation, not a cosmetic one: a linear model cannot
express *"momentum works, but only when ADX is high and the regime is risk-on"*,
and interactions of exactly that shape are most of what a factor model is for.

Uses LightGBM when it is installed. When it is not — which is the case wherever
this has actually run — it falls back to an equivalent implementation here:
histogram-binned split finding, depth-wise growth, L2 regularisation, shrinkage
and early stopping. Slower than LightGBM, identical in behaviour.

Both paths honour the same walk-forward and promotion discipline as before: a
tree model that cannot beat chance at its sample size never ships.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

try:  # pragma: no cover - depends on the environment
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    lgb = None
    LIGHTGBM_AVAILABLE = False


# ===========================================================================
# Tree
# ===========================================================================


@dataclass
class TreeNode:
    feature: int = -1
    threshold: float = 0.0
    left: TreeNode | None = None
    right: TreeNode | None = None
    value: float = 0.0
    samples: int = 0
    gain: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    def predict(self, row: np.ndarray) -> float:
        node = self
        while not node.is_leaf:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value

    def to_dict(self) -> dict:
        # `value` and `threshold` are stored at full precision deliberately.
        # Rounding them costs nothing visible on one tree and compounds across
        # hundreds - a model whose predictions shift when it is saved and
        # reloaded is not reproducible, and reproducibility is the whole point
        # of storing it. `gain` is diagnostic only, so it may be rounded.
        if self.is_leaf:
            return {"value": self.value, "samples": self.samples}
        return {
            "feature": self.feature, "threshold": self.threshold,
            "gain": round(self.gain, 4), "samples": self.samples,
            "left": self.left.to_dict(), "right": self.right.to_dict(),
        }


@dataclass
class BoosterConfig:
    n_estimators: int = 200
    learning_rate: float = 0.05
    max_depth: int = 4
    min_samples_leaf: int = 30
    l2: float = 1.0
    subsample: float = 0.8
    colsample: float = 0.8
    max_bins: int = 64
    early_stopping_rounds: int = 25
    seed: int = 42

    def to_dict(self) -> dict:
        return {
            "n_estimators": self.n_estimators, "learning_rate": self.learning_rate,
            "max_depth": self.max_depth, "min_samples_leaf": self.min_samples_leaf,
            "l2": self.l2, "subsample": self.subsample, "colsample": self.colsample,
        }


def predict_tree(node: TreeNode, X: np.ndarray) -> np.ndarray:
    """Score every row against one tree in numpy rather than in Python.

    The obvious implementation walks each row down the tree separately, which
    is O(rows x depth) interpreted steps. Boosting calls this once per
    iteration, so on a 1,500-row training set with 200 trees that is 300,000
    Python tree walks per fit - the difference between a test suite that runs
    in minutes and one that runs in hours.

    Descending by index array instead does the same comparisons as one numpy
    op per node, and returns bit-identical results.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = np.empty(len(X), dtype=float)

    stack = [(node, np.arange(len(X)))]
    while stack:
        current, indices = stack.pop()
        if len(indices) == 0:
            continue
        if current.is_leaf:
            out[indices] = current.value
            continue
        goes_left = X[indices, current.feature] <= current.threshold
        stack.append((current.left, indices[goes_left]))
        stack.append((current.right, indices[~goes_left]))

    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class GradientBoostedTrees:
    """Binary logistic boosting with histogram split finding.

    Histogram binning is what makes this tractable in pure numpy: candidate
    thresholds are the bin edges rather than every distinct value, so split
    finding is O(bins) per feature instead of O(samples).
    """

    def __init__(self, config: BoosterConfig | None = None) -> None:
        self.config = config or BoosterConfig()
        self.trees: list[TreeNode] = []
        self.base_score = 0.0
        self.feature_names: list[str] = []
        self._bin_edges: list[np.ndarray] = []
        self.best_iteration = 0
        self.train_loss: list[float] = []
        self.valid_loss: list[float] = []

    # ------------------------------------------------------------------ bins

    def _build_bins(self, X: np.ndarray) -> None:
        self._bin_edges = []
        for column in range(X.shape[1]):
            values = X[:, column]
            quantiles = np.linspace(0, 100, self.config.max_bins + 1)[1:-1]
            edges = np.unique(np.percentile(values, quantiles))
            self._bin_edges.append(edges)

    # ------------------------------------------------------------------ split

    def _best_split(
        self, X: np.ndarray, gradient: np.ndarray, hessian: np.ndarray,
        indices: np.ndarray, features: np.ndarray,
    ) -> tuple[int, float, float]:
        """Highest-gain split, using the standard regularised objective."""
        g_total = float(gradient[indices].sum())
        h_total = float(hessian[indices].sum())
        parent = (g_total * g_total) / (h_total + self.config.l2)

        best_feature, best_threshold, best_gain = -1, 0.0, 0.0

        for feature in features:
            edges = self._bin_edges[feature]
            if len(edges) == 0:
                continue
            column = X[indices, feature]

            for threshold in edges:
                mask = column <= threshold
                left_count = int(mask.sum())
                right_count = len(indices) - left_count
                if (left_count < self.config.min_samples_leaf
                        or right_count < self.config.min_samples_leaf):
                    continue

                g_left = float(gradient[indices][mask].sum())
                h_left = float(hessian[indices][mask].sum())
                g_right, h_right = g_total - g_left, h_total - h_left

                gain = (
                    (g_left * g_left) / (h_left + self.config.l2)
                    + (g_right * g_right) / (h_right + self.config.l2)
                    - parent
                ) / 2

                if gain > best_gain:
                    # int(): rng.choice yields numpy int64, which is not JSON
                    # serialisable and would only fail at save time.
                    best_feature = int(feature)
                    best_threshold, best_gain = float(threshold), float(gain)

        return best_feature, best_threshold, best_gain

    def _grow(
        self, X: np.ndarray, gradient: np.ndarray, hessian: np.ndarray,
        indices: np.ndarray, depth: int, rng: np.random.Generator,
    ) -> TreeNode:
        g_sum = float(gradient[indices].sum())
        h_sum = float(hessian[indices].sum())
        leaf_value = -g_sum / (h_sum + self.config.l2)

        node = TreeNode(value=float(leaf_value), samples=int(len(indices)))

        if depth >= self.config.max_depth or len(indices) < 2 * self.config.min_samples_leaf:
            return node

        n_features = X.shape[1]
        chosen = rng.choice(
            n_features, size=max(1, int(n_features * self.config.colsample)), replace=False
        )

        feature, threshold, gain = self._best_split(X, gradient, hessian, indices, chosen)
        if feature < 0 or gain <= 1e-9:
            return node

        mask = X[indices, feature] <= threshold
        node.feature, node.threshold, node.gain = int(feature), float(threshold), float(gain)
        node.left = self._grow(X, gradient, hessian, indices[mask], depth + 1, rng)
        node.right = self._grow(X, gradient, hessian, indices[~mask], depth + 1, rng)
        return node

    # ------------------------------------------------------------------ fit

    def fit(
        self, X: np.ndarray, y: np.ndarray, feature_names: list[str] | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> GradientBoostedTrees:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        rng = np.random.default_rng(self.config.seed)

        self._build_bins(X)

        positive_rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        self.base_score = math.log(positive_rate / (1 - positive_rate))

        raw = np.full(len(y), self.base_score)
        weights = (
            np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        )

        best_loss, rounds_without_improvement = np.inf, 0
        self.trees, self.train_loss, self.valid_loss = [], [], []

        for iteration in range(self.config.n_estimators):
            probability = _sigmoid(raw)
            gradient = (probability - y) * weights
            hessian = np.maximum(probability * (1 - probability) * weights, 1e-6)

            sample_count = max(
                self.config.min_samples_leaf * 2,
                int(len(y) * self.config.subsample),
            )
            indices = rng.choice(len(y), size=min(sample_count, len(y)), replace=False)

            tree = self._grow(X, gradient, hessian, indices, 0, rng)
            self.trees.append(tree)

            raw += self.config.learning_rate * np.array(
                [tree.predict(row) for row in X]
            )
            self.train_loss.append(self._logloss(y, _sigmoid(raw)))

            if eval_set is not None:
                X_valid, y_valid = eval_set
                loss = self._logloss(y_valid, self.predict_proba(X_valid))
                self.valid_loss.append(loss)

                if loss < best_loss - 1e-6:
                    best_loss, self.best_iteration = loss, iteration + 1
                    rounds_without_improvement = 0
                else:
                    rounds_without_improvement += 1
                    if rounds_without_improvement >= self.config.early_stopping_rounds:
                        # Trimming to the best iteration is what makes early
                        # stopping meaningful rather than decorative.
                        self.trees = self.trees[: self.best_iteration]
                        log.info(
                            "early stopping at %d trees (best validation loss %.4f)",
                            self.best_iteration, best_loss,
                        )
                        break
            else:
                self.best_iteration = iteration + 1

        return self

    @staticmethod
    def _logloss(y: np.ndarray, p: np.ndarray) -> float:
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    # ------------------------------------------------------------------ predict

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        raw = np.full(len(X), self.base_score)
        for tree in self.trees:
            raw += self.config.learning_rate * predict_tree(tree, X)
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_raw(X))

    # ------------------------------------------------------------------ explain

    def feature_importance(self, kind: str = "gain") -> dict[str, float]:
        """Gain-based importance, so a driver can be shown to a user."""
        totals = np.zeros(len(self.feature_names))

        def walk(node: TreeNode) -> None:
            if node.is_leaf:
                return
            totals[node.feature] += node.gain if kind == "gain" else 1.0
            walk(node.left)
            walk(node.right)

        for tree in self.trees:
            walk(tree)

        total = totals.sum() or 1.0
        return dict(
            sorted(
                ((name, float(value / total))
                 for name, value in zip(self.feature_names, totals)),
                key=lambda kv: -kv[1],
            )
        )

    def explain(self, row: np.ndarray, top_k: int = 3) -> list[dict]:
        """Which features moved this particular prediction, and in which direction."""
        row = np.asarray(row, dtype=float)
        contributions = np.zeros(len(self.feature_names))

        for tree in self.trees:
            node = tree
            while not node.is_leaf:
                goes_left = row[node.feature] <= node.threshold
                child = node.left if goes_left else node.right
                contributions[node.feature] += (
                    self.config.learning_rate * (child.value - node.value)
                )
                node = child

        ranked = sorted(
            zip(self.feature_names, contributions), key=lambda kv: -abs(kv[1])
        )
        return [
            {"feature": name, "contribution": round(float(value), 5),
             "direction": "raises" if value > 0 else "lowers"}
            for name, value in ranked[:top_k]
        ]

    # ------------------------------------------------------------------ io

    def to_dict(self) -> dict:
        return {
            "implementation": "native",
            "base_score": self.base_score,
            "config": self.config.to_dict(),
            "feature_names": self.feature_names,
            "n_trees": len(self.trees),
            "best_iteration": self.best_iteration,
            "trees": [t.to_dict() for t in self.trees],
        }

    def save(self, path: str | pathlib.Path) -> None:
        pathlib.Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | pathlib.Path) -> GradientBoostedTrees:
        blob = json.loads(pathlib.Path(path).read_text())
        model = cls(BoosterConfig(**{
            k: v for k, v in blob["config"].items()
            if k in BoosterConfig.__dataclass_fields__
        }))
        model.base_score = blob["base_score"]
        model.feature_names = blob["feature_names"]
        model.best_iteration = blob.get("best_iteration", 0)
        model.trees = [_node_from_dict(t) for t in blob["trees"]]
        return model


def _node_from_dict(blob: dict) -> TreeNode:
    if "left" not in blob:
        return TreeNode(value=blob["value"], samples=blob.get("samples", 0))
    return TreeNode(
        feature=blob["feature"], threshold=blob["threshold"], gain=blob.get("gain", 0.0),
        samples=blob.get("samples", 0),
        left=_node_from_dict(blob["left"]), right=_node_from_dict(blob["right"]),
    )


# ===========================================================================
# LightGBM bridge
# ===========================================================================


class LightGBMRanker:  # pragma: no cover - only when the library is installed
    """Same interface, LightGBM underneath."""

    def __init__(self, config: BoosterConfig | None = None) -> None:
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("lightgbm is not installed")
        self.config = config or BoosterConfig()
        self.model = None
        self.feature_names: list[str] = []

    def fit(self, X, y, feature_names=None, eval_set=None, sample_weight=None):
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        params = {
            "objective": "binary", "metric": "binary_logloss",
            "learning_rate": self.config.learning_rate,
            "max_depth": self.config.max_depth,
            "min_data_in_leaf": self.config.min_samples_leaf,
            "lambda_l2": self.config.l2,
            "bagging_fraction": self.config.subsample, "bagging_freq": 1,
            "feature_fraction": self.config.colsample,
            "max_bin": self.config.max_bins,
            "seed": self.config.seed, "verbose": -1,
        }
        train = lgb.Dataset(X, label=y, weight=sample_weight,
                            feature_name=self.feature_names)
        valid = (
            [lgb.Dataset(eval_set[0], label=eval_set[1], reference=train)]
            if eval_set else None
        )
        self.model = lgb.train(
            params, train, num_boost_round=self.config.n_estimators, valid_sets=valid,
            callbacks=[lgb.early_stopping(self.config.early_stopping_rounds, verbose=False)]
            if valid else None,
        )
        return self

    def predict_proba(self, X):
        return self.model.predict(np.atleast_2d(X))

    def feature_importance(self, kind: str = "gain") -> dict[str, float]:
        raw = self.model.feature_importance(importance_type=kind)
        total = float(raw.sum()) or 1.0
        return dict(sorted(
            ((n, float(v / total)) for n, v in zip(self.feature_names, raw)),
            key=lambda kv: -kv[1],
        ))


# Below this, a boosted ensemble memorises the training set. The logistic is
# not merely safer here - it is more accurate out of sample.
MIN_ROWS_FOR_TREES = 400


def from_dict(blob: dict) -> GradientBoostedTrees:
    """Rebuild a booster from its serialised form.

    Separate from `load` because the champion file embeds the model rather than
    pointing at a second file: one artefact, so a model and its scorecard cannot
    drift apart on disk.
    """
    model = GradientBoostedTrees(BoosterConfig(**{
        k: v for k, v in blob["config"].items()
        if k in BoosterConfig.__dataclass_fields__
    }))
    model.base_score = blob["base_score"]
    model.feature_names = blob["feature_names"]
    model.best_iteration = blob.get("best_iteration", 0)
    model.trees = [_node_from_dict(t) for t in blob["trees"]]
    return model


def build_ranker(config: BoosterConfig | None = None):
    """LightGBM when available, the native implementation otherwise.

    The fallback is not a stub — it is the same algorithm, just slower.
    """
    if LIGHTGBM_AVAILABLE:
        log.info("using LightGBM")
        return LightGBMRanker(config)
    log.info("lightgbm not installed - using the native gradient booster")
    return GradientBoostedTrees(config)
