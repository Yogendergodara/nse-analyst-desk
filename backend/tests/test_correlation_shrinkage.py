"""Ledoit-Wolf shrinkage for the correlation matrix (QUERY_ROUTING §14.3 N7, H22).

The sample correlation of 15 stocks over 60 days is mostly noise, and with fewer days than stocks it
is not even a valid correlation matrix. What matters: the result is always a valid (positive
definite) correlation matrix, it pulls noise toward zero on data with nothing in it, and it does not
wash out a real relationship.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import risk as riskmod


def _returns(n, p, seed=0):
    rng = np.random.default_rng(seed)
    return {f"S{i:02d}": pd.Series(rng.normal(0, 0.01, n)) for i in range(p)}


def test_the_cross_check_against_the_reference_implementation():
    """The published estimator (Ledoit & Wolf 2004), as scikit-learn implements it: same shrinkage
    intensity, same shrunk covariance. Skipped where scikit-learn is not installed (it is not a
    dependency of this project; it is only the reference)."""
    covariance = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 12)) @ rng.normal(size=(12, 12)) * 0.01
    cov, lam = riskmod.ledoit_wolf_covariance(X)
    ref_cov, ref_lam = covariance.ledoit_wolf(X)
    assert lam == pytest.approx(ref_lam, rel=1e-9)
    assert np.allclose(cov, ref_cov, rtol=1e-9, atol=1e-15)


def test_the_result_is_a_valid_correlation_matrix_even_with_fewer_days_than_stocks():
    """The headline failure: 30 stocks over 20 days. The sample correlation is singular (it cannot
    describe 30 independent bets from 20 observations); the shrunk one is not."""
    returns = _returns(n=20, p=30)
    sample = pd.DataFrame(returns).corr().to_numpy()
    shrunk = riskmod.correlation_matrix(returns).to_numpy()          # default: shrinks because it must

    assert np.linalg.eigvalsh(sample).min() < 1e-9
    assert np.linalg.eigvalsh(shrunk).min() > 1e-6
    assert np.allclose(np.diag(shrunk), 1.0) and np.allclose(shrunk, shrunk.T)
    assert np.all(np.abs(shrunk) <= 1.0 + 1e-12)


def test_the_null_on_independent_returns_shrinkage_pulls_the_estimate_toward_zero():
    """Nothing is correlated, so every off-diagonal value is noise. Shrinkage must remove a large
    part of it; the plain sample estimate reports 'relationships' that are not there."""
    sample_noise, shrunk_noise, lambdas = [], [], []
    for seed in range(60):
        returns = _returns(n=60, p=15, seed=seed)
        off = ~np.eye(15, dtype=bool)
        sample_noise.append(np.abs(pd.DataFrame(returns).corr().to_numpy()[off]).mean())
        shrunk_noise.append(np.abs(riskmod.correlation_matrix(returns, shrink=True).to_numpy()[off]).mean())
        lambdas.append(riskmod.ledoit_wolf_covariance(pd.DataFrame(returns).to_numpy())[1])
    assert np.mean(shrunk_noise) < 0.6 * np.mean(sample_noise)
    assert np.mean(lambdas) > 0.3, "on pure noise the intensity should be high"


def _pair_returns(rho, n=60, p=15, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, p))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    return {f"A{i:02d}": pd.Series(z[:, i]) for i in range(p)}


def test_by_default_a_real_cluster_is_not_shrunk_away_when_the_sample_is_valid():
    """The finding behind the default: with 15 assets and 60 days a true 0.90 pair is measured at 0.90
    by the sample estimate and at about 0.26 once shrunk toward the identity. Diversification clusters
    at 0.80, so shrinking by default would keep real duplicates."""
    returns = _pair_returns(0.9)
    default = riskmod.correlation_matrix(returns)
    forced = riskmod.correlation_matrix(returns, shrink=True)
    assert default.loc["A00", "A01"] > 0.8
    assert forced.loc["A00", "A01"] < 0.5                       # the cost, stated
    # ...though the shrunk matrix still ranks the real pair first, above every noise pair (by less
    # than 2x on this draw: shrinkage compresses everything, it does not isolate the pair).
    noise = np.abs(forced.to_numpy()[np.triu_indices(15, 2)]).max()
    assert forced.loc["A00", "A01"] > noise
    kept = riskmod.diversify(sorted(returns), default)
    assert not {"A00", "A01"} <= set(kept), "diversify must drop one of a true 0.90 pair"


def test_independent_noise_never_reaches_the_diversify_threshold_on_the_sample_estimate():
    """The premise check: sample noise among 15 assets over 60 days stays well under 0.80."""
    worst = max(np.abs(riskmod.correlation_matrix(_returns(60, 15, seed=s)).to_numpy()
                       [~np.eye(15, dtype=bool)]).max() for s in range(100))
    assert worst < 0.70


def test_a_duplicate_is_still_removed_by_diversification():
    """The cycle uses this matrix to drop the second name of a pair that is one bet."""
    base = pd.Series(np.random.default_rng(5).normal(0, 0.01, 120))
    returns = {"A": base, "B": base * 1.0001,
               "C": pd.Series(np.random.default_rng(6).normal(0, 0.01, 120))}
    kept = riskmod.diversify(["A", "B", "C"], riskmod.correlation_matrix(returns))
    assert "A" in kept and "B" not in kept and "C" in kept


def test_a_flat_series_is_not_given_a_correlation_of_zero():
    """A stock that did not move has an undefined correlation with everything. Reporting 0.0 would
    read as 'measured, and unrelated'; it is left out of the matrix instead."""
    returns = _returns(n=60, p=5)
    returns["FLAT"] = pd.Series(np.zeros(60))
    corr = riskmod.correlation_matrix(returns)
    assert "FLAT" not in corr.columns and corr.shape == (5, 5)


def test_too_little_data_returns_nothing_rather_than_a_number():
    assert riskmod.correlation_matrix({"A": pd.Series([0.01, 0.02, 0.0])}).empty
    assert riskmod.correlation_matrix(_returns(n=2, p=4)).empty


def test_the_estimate_is_deterministic():
    returns = _returns(n=60, p=10, seed=4)
    assert riskmod.correlation_matrix(returns).equals(riskmod.correlation_matrix(returns))
