"""Volatility-scaled momentum weight (H26): the null, the response to turbulence, the refusal, and
that the profile's weights still sum to 1."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphadesk.algo import profiles as P
from alphadesk.algo import vol_scaled_momentum as vsm

N_DAYS, N_NAMES = 400, 60


def _closes(rng, vol_path):
    idx = pd.bdate_range("2024-01-01", periods=N_DAYS)
    rets = rng.normal(0, 1, (N_DAYS, N_NAMES)) * vol_path[:, None]
    return {f"S{i:02d}": pd.Series(100 * np.cumprod(1 + rets[:, i]), index=idx) for i in range(N_NAMES)}


def test_the_null_constant_volatility_leaves_the_weight_alone():
    """Nothing about the momentum factor changed over time, so the multiplier must sit near 1:
    averaged over 30 draws within 0.1, and no single draw at a clip bound."""
    ms = [vsm.momentum_multiplier(_closes(np.random.default_rng(s), np.full(N_DAYS, 0.02)))[0]
          for s in range(30)]
    assert all(m is not None and vsm.BOUNDS[0] < m < vsm.BOUNDS[1] for m in ms)
    assert abs(np.mean(ms) - 1.0) < 0.1


def test_a_turbulent_recent_half_year_lowers_the_momentum_weight():
    vol = np.full(N_DAYS, 0.015)
    vol[-vsm.RECENT:] = 0.045                                  # three times the volatility
    ms = [vsm.momentum_multiplier(_closes(np.random.default_rng(s), vol))[0] for s in range(10)]
    assert all(m < 0.8 for m in ms)


def test_too_little_history_is_not_scaled():
    """The refusal: under a year of factor returns there is no 'own average' to compare with."""
    rng = np.random.default_rng(0)
    short = {s: c.tail(200) for s, c in _closes(rng, np.full(N_DAYS, 0.02)).items()}
    assert vsm.momentum_multiplier(short)[0] is None
    assert vsm.momentum_multiplier({"A": short["S00"]})[0] is None          # too few names


def test_the_profile_weights_still_sum_to_one_and_momentum_gives_weight_away():
    rng = np.random.default_rng(3)
    raw = {f"N{i:02d}": {f: float(rng.normal()) for f in P.FEATURES} for i in range(30)}
    sectors = {s: "X" for s in raw}
    spec = lambda s: P.DEFAULT_SLEEVES                                      # noqa: E731
    plain = P.score_profile(P.DEFAULT_PROFILE, raw, sectors, spec, features=P.FEATURES)
    scaled = P.score_profile(P.DEFAULT_PROFILE, raw, sectors, spec, features=P.FEATURES,
                             regime={"momentum": 0.5})
    assert abs(sum(scaled.sleeve_weights.values()) - 1.0) < 1e-12
    assert scaled.sleeve_weights["momentum"] < plain.sleeve_weights["momentum"]
    assert all(scaled.sleeve_weights[s] > plain.sleeve_weights[s]
               for s in plain.sleeve_weights if s != "momentum")
