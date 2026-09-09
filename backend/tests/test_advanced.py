"""Tests for the upgraded algorithms.

Each one is checked against a property the simpler version it replaced could
not satisfy - otherwise the upgrade is just more code.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from alphadesk.algo.advanced import (
    IsotonicCalibrator, detect_anomalies, expected_calibration_error, fit_garch,
    hierarchical_cluster, multi_timeframe_trend,
)


def _series(returns: np.ndarray, start: float = 100.0) -> pd.Series:
    idx = pd.DatetimeIndex(
        [datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)
         for i in range(len(returns) + 1)]
    )
    return pd.Series(start * np.exp(np.concatenate([[0], np.cumsum(returns)])), index=idx)


def _ohlcv(n: int = 300, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.014, n)
    close = 1000 * np.exp(np.cumsum(rets))
    idx = pd.DatetimeIndex(
        [datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(n)]
    )
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close * (1 + abs(rng.normal(0, 0.006, n))),
            "low": close * (1 - abs(rng.normal(0, 0.006, n))),
            "close": close,
            "volume": rng.integers(1_000_000, 2_000_000, n).astype(float),
        },
        index=idx,
    )


# ------------------------------------------------------------------ GARCH


def test_garch_recovers_a_planted_volatility_process():
    rng = np.random.default_rng(11)
    omega, alpha, beta = 2e-6, 0.09, 0.88

    sigma2, rets = omega / (1 - alpha - beta), []
    for _ in range(1500):
        r = rng.normal(0, np.sqrt(sigma2))
        rets.append(r)
        sigma2 = omega + alpha * r * r + beta * sigma2

    fit = fit_garch(_series(np.array(rets)))
    assert fit.converged
    assert 0.85 < fit.persistence < 1.0, f"persistence {fit.persistence}"
    realised = float(np.std(rets) * np.sqrt(252) * 100)
    assert abs(fit.long_run_vol - realised) / realised < 0.5


def test_garch_mean_reverts_after_a_shock():
    """The property EWMA cannot express: today's vol is not tomorrow's."""
    rng = np.random.default_rng(3)
    calm = rng.normal(0, 0.006, 600).tolist()
    shock = rng.normal(0, 0.05, 15).tolist()          # a violent fortnight
    fit = fit_garch(_series(np.array(calm + shock)))

    spot = fit.annualised_vol
    ahead = fit.forecast(horizon=20)
    assert ahead < spot, "a mean-reverting forecast must sit below a shocked spot vol"
    assert ahead > fit.long_run_vol * 0.8


def test_garch_degrades_honestly_on_short_series():
    fit = fit_garch(_series(np.random.default_rng(1).normal(0, 0.01, 30)))
    assert not fit.converged, "must not claim a fit it cannot support"
    assert fit.annualised_vol > 0


def test_garch_forecast_is_stable_over_horizons():
    fit = fit_garch(_series(np.random.default_rng(7).normal(0, 0.012, 800)))
    values = [fit.forecast(h) for h in (1, 5, 10, 30)]
    assert all(v > 0 for v in values)
    assert max(values) / min(values) < 3


# ------------------------------------------------------------------ calibration


def test_isotonic_fixes_a_systematically_overconfident_model():
    """The whole point: raw scores that claim more than they deliver."""
    rng = np.random.default_rng(4)
    n = 600
    truth = rng.random(n) * 0.5                 # real hit probability 0-50%
    outcomes = (rng.random(n) < truth).astype(float)
    raw = truth * 2                             # model claims double

    before = expected_calibration_error(raw, outcomes)
    after = expected_calibration_error(
        IsotonicCalibrator().fit(raw, outcomes).predict(raw), outcomes
    )
    assert after < before / 2, f"calibration error {before:.3f} -> {after:.3f}"


def test_calibrator_preserves_ranking():
    rng = np.random.default_rng(8)
    scores = rng.random(300)
    outcomes = (rng.random(300) < scores).astype(float)

    cal = IsotonicCalibrator().fit(scores, outcomes)
    p = np.asarray(cal.predict(np.sort(scores)))
    assert np.all(np.diff(p) >= -1e-9), "isotonic output must be non-decreasing"


def test_uncalibrated_falls_back_to_the_documented_prior():
    cal = IsotonicCalibrator()
    assert not cal.fitted
    p = cal.predict(0.0)
    assert 0.2 < p < 0.5, "neutral score should land near the base rate, not 0.5"


def test_reliability_curve_reports_buckets():
    rng = np.random.default_rng(2)
    scores = rng.random(400)
    outcomes = (rng.random(400) < scores).astype(float)
    curve = IsotonicCalibrator().fit(scores, outcomes).reliability(scores, outcomes)
    assert curve and all({"predicted", "actual", "n"} <= set(b) for b in curve)


# ------------------------------------------------------------------ clustering


def test_clustering_catches_a_transitive_cluster():
    """A~B and B~C, but A vs C below the bar - greedy pairwise keeps A and C."""
    rng = np.random.default_rng(6)
    base = rng.normal(0, 0.01, 250)
    a = base + rng.normal(0, 0.004, 250)
    b = base + rng.normal(0, 0.004, 250)
    c = base + rng.normal(0, 0.004, 250)
    independent = rng.normal(0, 0.01, 250)

    corr = pd.DataFrame({"A": a, "B": b, "C": c, "D": independent}).corr()
    result = hierarchical_cluster(corr, threshold=0.6, ranking=["A", "B", "C", "D"])

    assert result.labels["A"] == result.labels["B"] == result.labels["C"]
    assert result.labels["D"] != result.labels["A"]
    assert set(result.representatives) == {"A", "D"}


def test_uncorrelated_names_all_survive():
    rng = np.random.default_rng(9)
    corr = pd.DataFrame({k: rng.normal(0, 0.01, 300) for k in "ABCD"}).corr()
    result = hierarchical_cluster(corr, threshold=0.7)
    assert len(result.representatives) == 4


def test_clustering_prefers_the_higher_ranked_member():
    rng = np.random.default_rng(12)
    base = rng.normal(0, 0.01, 250)
    corr = pd.DataFrame(
        {"LOW": base + rng.normal(0, 0.001, 250), "TOP": base + rng.normal(0, 0.001, 250)}
    ).corr()
    result = hierarchical_cluster(corr, threshold=0.7, ranking=["TOP", "LOW"])
    assert result.representatives == ["TOP"]


def test_empty_and_single_inputs_are_safe():
    assert hierarchical_cluster(pd.DataFrame()).representatives == []
    single = pd.DataFrame({"A": [1.0]}, index=["A"])
    assert hierarchical_cluster(single).representatives == ["A"]


# ------------------------------------------------------------------ anomalies


def test_volume_spike_is_detected():
    df = _ohlcv()
    df.iloc[-1, df.columns.get_loc("volume")] = df["volume"].median() * 12
    kinds = {a.kind for a in detect_anomalies(df)}
    assert "volume_spike" in kinds


def test_a_single_prior_spike_does_not_mask_the_next_one():
    """Mean/std would be inflated by the earlier spike; median/MAD is not."""
    df = _ohlcv()
    df.iloc[-30, df.columns.get_loc("volume")] = df["volume"].median() * 20
    df.iloc[-1, df.columns.get_loc("volume")] = df["volume"].median() * 8
    assert "volume_spike" in {a.kind for a in detect_anomalies(df)}


def test_price_gap_is_detected():
    df = _ohlcv()
    df.iloc[-1, df.columns.get_loc("open")] = df["close"].iloc[-2] * 1.12
    assert "price_gap" in {a.kind for a in detect_anomalies(df)}


def test_quiet_series_produces_no_anomalies():
    idx = pd.DatetimeIndex(
        [datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(120)]
    )
    df = pd.DataFrame(
        {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1_000_000.0},
        index=idx,
    )
    assert detect_anomalies(df) == []


def test_severity_scales_with_the_zscore():
    from alphadesk.algo.advanced import Anomaly

    assert Anomaly("x", 5.0, "").severity == "high"
    assert Anomaly("x", 3.2, "").severity == "medium"
    assert Anomaly("x", 2.0, "").severity == "low"


# ------------------------------------------------------------------ multi-timeframe


def test_uptrend_aligns_across_timeframes():
    rng = np.random.default_rng(5)
    n = 400
    close = 100 * np.exp(np.cumsum(rng.normal(0.0025, 0.008, n)))
    idx = pd.DatetimeIndex(
        [datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(n)]
    )
    df = pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
         "volume": 1e6},
        index=idx,
    )
    result = multi_timeframe_trend(df)
    assert result["daily"]["trend"] == "up"
    assert result["monthly"]["trend"] == "up"
    assert result["aligned"] is True
    assert result["net_score"] > 0


def test_conflicting_timeframes_are_reported_as_mixed():
    n = 400
    rng = np.random.default_rng(3)
    up = np.cumsum(rng.normal(0.003, 0.006, n - 40))
    down = up[-1] + np.cumsum(rng.normal(-0.006, 0.006, 40))
    close = 100 * np.exp(np.concatenate([up, down]))
    idx = pd.DatetimeIndex(
        [datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(n)]
    )
    df = pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
         "volume": 1e6},
        index=idx,
    )
    result = multi_timeframe_trend(df)
    assert result["aligned"] is False
    assert result["daily"]["trend"] != result["monthly"]["trend"]


def test_short_history_is_refused():
    assert "error" in multi_timeframe_trend(_ohlcv(20))
