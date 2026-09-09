"""Learning to rank (ALGORITHMS.md #14, LambdaMART).

The task is "of these fifty, which ten", not "what is P(this one works)".
These tests check the ranking metrics against hand-computable answers, then
check that the model learns an ordering a pointwise classifier cannot.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from alphadesk.algo import ltr


def _ranking_problem(dates=40, per_date=30, features=6, seed=7, linear=False):
    """A cross-sectional ranking task with a known signal in it."""
    rng = np.random.default_rng(seed)
    X, forward, groups = [], [], []

    for date in range(dates):
        block = rng.normal(size=(per_date, features))
        if linear:
            score = 1.5 * block[:, 2] - block[:, 3]
        else:
            score = block[:, 0] * block[:, 1] + 1.5 * block[:, 2] - block[:, 3]
        X.append(block)
        forward.append(score + rng.normal(scale=0.5, size=per_date))
        groups += [date] * per_date

    return np.vstack(X), np.concatenate(forward), np.array(groups)


# ===========================================================================
# metrics
# ===========================================================================


def test_dcg_matches_a_hand_computed_value():
    """gain = 2^rel - 1, discount = 1/log2(position + 1)."""
    relevance = np.array([3.0, 2.0])
    expected = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    assert ltr.dcg(relevance) == pytest.approx(expected)


def test_a_perfect_ordering_scores_one():
    relevance = np.array([3.0, 2.0, 1.0, 0.0])
    assert ltr.ndcg(relevance, relevance) == pytest.approx(1.0)


def test_a_reversed_ordering_scores_well_below_one():
    relevance = np.array([3.0, 2.0, 1.0, 0.0])
    assert ltr.ndcg(-relevance, relevance) < 0.7


def test_nothing_relevant_is_nan_not_a_perfect_score():
    """Every ordering of an all-zero list is equally good. Calling that 1.0
    would flatter a model that learned nothing on a quiet month."""
    assert math.isnan(ltr.ndcg(np.array([1.0, 2.0, 3.0]), np.zeros(3)))


def test_ndcg_only_looks_at_the_top_k():
    """Ordering the bottom forty correctly earns nothing, because nobody acts
    on the bottom forty."""
    relevance = np.array([3.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    good_head = np.array([10.0, 9.0, 1.0, 2.0, 3.0, 4.0])
    same_head = np.array([10.0, 9.0, 4.0, 3.0, 2.0, 1.0])

    assert ltr.ndcg(good_head, relevance, k=2) == pytest.approx(
        ltr.ndcg(same_head, relevance, k=2)
    )


def test_an_empty_list_does_not_raise():
    assert ltr.dcg(np.array([])) == 0.0
    assert ltr.ndcg(np.array([]), np.array([])) == 0.0


def test_mean_ndcg_weights_each_date_equally():
    """Pooling would let one date with many names dominate. Each date is one
    decision regardless of how many candidates it had."""
    scores = np.array([3.0, 2.0, 1.0] + [1.0, 2.0, 3.0] * 10)
    relevance = np.array([3.0, 2.0, 1.0] + [3.0, 2.0, 1.0] * 10)
    groups = np.array([0, 0, 0] + [1] * 30)

    pooled = ltr.ndcg(scores, relevance)
    averaged = ltr.mean_ndcg(scores, relevance, groups)

    assert averaged != pytest.approx(pooled)
    assert 0.0 < averaged < 1.0


def test_precision_at_k_counts_winners_in_the_top_slots():
    scores = np.array([5.0, 4.0, 3.0, 2.0])
    relevance = np.array([1.0, 0.0, 1.0, 0.0])
    groups = np.zeros(4)

    assert ltr.precision_at_k(scores, relevance, groups, k=2) == pytest.approx(0.5)
    assert ltr.precision_at_k(scores, relevance, groups, k=4) == pytest.approx(0.5)


# ===========================================================================
# labels
# ===========================================================================


def test_relevance_is_graded_within_each_date():
    """A rising market must not label every stock relevant, nor a falling one
    label nothing. The comparison is always cross-sectional."""
    groups = np.array([0] * 10 + [1] * 10)
    returns = np.concatenate([np.arange(10.0), np.arange(10.0) + 100.0])

    relevance = ltr.graded_relevance(returns, groups, grades=4)

    assert relevance[:10].tolist() == relevance[10:].tolist()
    assert set(relevance.tolist()) == {0.0, 1.0, 2.0, 3.0}


def test_the_best_name_of_a_date_gets_the_top_grade():
    groups = np.zeros(12)
    returns = np.arange(12.0)
    relevance = ltr.graded_relevance(returns, groups, grades=4)

    assert relevance[-1] == 3.0
    assert relevance[0] == 0.0


def test_grading_is_finer_than_a_binary_label():
    """The binary hit/miss label says the best name of the month and a marginal
    one are interchangeable. For a ranker they are not."""
    groups = np.zeros(20)
    relevance = ltr.graded_relevance(np.arange(20.0), groups, grades=4)
    assert len(set(relevance.tolist())) == 4


def test_a_single_name_on_a_date_is_left_alone():
    relevance = ltr.graded_relevance(np.array([5.0]), np.array([0]))
    assert relevance.tolist() == [0.0]


# ===========================================================================
# the model
# ===========================================================================


def test_it_learns_a_ranking_that_holds_out_of_sample():
    X, forward, groups = _ranking_problem()
    relevance = ltr.graded_relevance(forward, groups)
    split = 30 * 30

    model = ltr.LambdaMART(k=10)
    report = model.fit(X[:split], relevance[:split], groups[:split])
    assert report.trained

    scores = model.predict(X[split:])
    learned = ltr.mean_ndcg(scores, relevance[split:], groups[split:])
    random = ltr.mean_ndcg(
        np.random.default_rng(0).normal(size=len(scores)),
        relevance[split:], groups[split:],
    )

    assert learned > 0.85
    assert learned > random + 0.2, f"learned {learned:.3f} vs random {random:.3f}"


def test_the_training_report_states_what_it_saw():
    X, forward, groups = _ranking_problem(dates=20)
    report = ltr.LambdaMART().fit(X, ltr.graded_relevance(forward, groups), groups)

    assert report.trained
    assert report.groups == 20
    assert report.rows == len(X)
    assert 0.0 < report.mean_ndcg <= 1.0
    assert "precision_at_10" in report.to_dict()


def test_too_few_dates_is_refused_with_a_reason():
    """With two dates it memorises the ones it saw. Refusing is the honest
    outcome; fitting anyway produces a confident model that learned nothing."""
    X, forward, groups = _ranking_problem(dates=2)
    report = ltr.LambdaMART().fit(X, ltr.graded_relevance(forward, groups), groups)

    assert not report.trained
    assert "dates" in report.reason
    assert str(ltr.MIN_GROUP_SIZE) in report.reason


def test_dates_with_too_few_candidates_are_dropped():
    """Ranking eight names is a decision. Ranking two is not."""
    X, forward, groups = _ranking_problem(dates=10, per_date=20)
    groups = groups.copy()
    groups[:3] = 99                       # a date with only three candidates

    report = ltr.LambdaMART().fit(X, ltr.graded_relevance(forward, groups), groups)

    assert report.trained
    assert report.groups == 10, "the three-name date should not count as a date"
    assert report.rows == len(X) - 3, "its rows should not be trained on"


def test_an_untrained_model_predicts_zero_rather_than_guessing():
    model = ltr.LambdaMART()
    assert model.predict(np.zeros((5, 6))).tolist() == [0.0] * 5


def test_the_squashed_score_is_monotone_in_the_ranking_score():
    """`predict_proba` exists only so this can share the ranker's interface.
    It must preserve the ordering exactly, and it is not a calibrated
    probability of anything."""
    X, forward, groups = _ranking_problem(dates=15)
    model = ltr.LambdaMART()
    model.fit(X, ltr.graded_relevance(forward, groups), groups)

    raw = model.predict(X[:50])
    squashed = model.predict_proba(X[:50])

    assert np.array_equal(np.argsort(raw), np.argsort(squashed))
    assert ((squashed >= 0) & (squashed <= 1)).all()


def test_the_docstring_warns_that_it_is_not_calibrated():
    """A ranking score shown to a user as "probability of hitting target"
    would be a fabricated number."""
    assert "not calibrated" in ltr.LambdaMART.predict_proba.__doc__.lower()


def test_it_survives_a_round_trip_to_disk():
    """Reproducibility: a model that scores differently after a restart makes
    every audit trail worthless."""
    X, forward, groups = _ranking_problem(dates=15)
    model = ltr.LambdaMART()
    model.fit(X, ltr.graded_relevance(forward, groups), groups, feature_names=[
        f"f{i}" for i in range(X.shape[1])
    ])

    restored = ltr.from_dict(model.to_dict())

    np.testing.assert_allclose(model.predict(X[:40]), restored.predict(X[:40]))
    assert restored.feature_names == model.feature_names


def test_the_serialised_form_names_the_implementation():
    X, forward, groups = _ranking_problem(dates=15)
    model = ltr.LambdaMART()
    model.fit(X, ltr.graded_relevance(forward, groups), groups)

    assert model.to_dict()["implementation"] == "lambdamart"


def test_feature_importance_is_reported():
    X, forward, groups = _ranking_problem(dates=15)
    names = [f"f{i}" for i in range(X.shape[1])]
    model = ltr.LambdaMART()
    model.fit(X, ltr.graded_relevance(forward, groups), groups, feature_names=names)

    importance = model.feature_importance()
    assert importance
    assert set(importance) <= set(names)


def test_an_all_equal_relevance_date_contributes_no_gradient():
    """Every name equally good: there is no pair to learn from, and inventing
    one would be fitting noise."""
    model = ltr.LambdaMART()
    gradient, hessian = model._lambdas(np.arange(10.0), np.zeros(10))

    assert not gradient.any()
    assert not hessian.any()


def test_the_gradient_pushes_the_better_document_up():
    """The sign convention: a document that should rank higher gets a negative
    gradient, because the tree fits the negative gradient."""
    model = ltr.LambdaMART()
    # document 0 is more relevant but currently scored lower
    gradient, _ = model._lambdas(np.array([0.0, 1.0]), np.array([3.0, 0.0]))

    assert gradient[0] < 0
    assert gradient[1] > 0


def test_the_gradient_tracks_how_much_ndcg_is_available():
    """The weighting that is the whole idea of LambdaMART, stated correctly.

    A good name buried at rank 16 has a great deal of NDCG to gain by moving
    up, so it gets a large gradient. The same name already at rank 1 is nearly
    where it belongs and gets a small one. A logloss gradient cannot express
    that difference at all - it treats both as the same misclassification.
    """
    model = ltr.LambdaMART(k=10)
    n = 20
    scores = np.arange(n, dtype=float)[::-1]      # position == index

    def gradient_for(position: int) -> float:
        relevance = np.zeros(n)
        relevance[position] = 3.0
        gradient, _ = model._lambdas(scores, relevance)
        return abs(gradient[position])

    assert gradient_for(16) > gradient_for(1), (
        "a good name buried deep in the list should pull harder than one "
        "already near the top"
    )


def test_an_adjacent_swap_costs_less_the_deeper_it_happens():
    """The discount curve, which is what produces the weighting: swapping ranks
    1 and 2 changes NDCG far more than swapping ranks 16 and 17."""
    import math

    def swap_cost(position: int) -> float:
        a = 1.0 / math.log2(position + 2)
        b = 1.0 / math.log2(position + 3)
        return abs(a - b)

    assert swap_cost(0) > swap_cost(15) * 10


def test_beyond_k_the_ordering_stops_being_scored():
    """NDCG@10 is indifferent to how the tail is arranged, which is correct:
    nobody trades rank 40 against rank 41."""
    relevance = np.array([3.0, 2.0] + [1.0] * 18)
    good_tail = np.concatenate([[100.0, 99.0], np.arange(18, dtype=float)[::-1]])
    bad_tail = np.concatenate([[100.0, 99.0], np.arange(18, dtype=float)])

    assert ltr.ndcg(good_tail, relevance, k=2) == pytest.approx(
        ltr.ndcg(bad_tail, relevance, k=2)
    )
