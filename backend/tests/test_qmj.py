"""Quality minus junk (H23): the published pieces, the null, the refusals, and that it is wired."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphadesk.algo import profiles as P
from alphadesk.algo import qmj
from alphadesk.algo.presets import BEGINNER
from alphadesk.algo.size_profiles import SIZE_PROFILES


def _statement(rng, scale=1.0):
    ta = 1e10 * scale
    return {"total_assets": ta, "revenue": ta * rng.uniform(0.5, 1.5),
            "gross_profit": ta * rng.uniform(0.1, 0.5), "net_income": ta * rng.uniform(-0.02, 0.12),
            "cash_flow_ops": ta * rng.uniform(0.0, 0.15), "total_equity": ta * rng.uniform(0.3, 0.6),
            "current_assets": ta * rng.uniform(0.3, 0.5), "current_liabilities": ta * rng.uniform(0.1, 0.3),
            "total_liabilities": ta * rng.uniform(0.4, 0.7), "retained_earnings": ta * rng.uniform(0.0, 0.3),
            "long_term_debt": ta * rng.uniform(0.0, 0.3), "depreciation": ta * 0.03,
            "ebit": ta * rng.uniform(0.0, 0.15), "market_cap": ta * rng.uniform(0.5, 3.0),
            "shares_outstanding": 1e8 * rng.uniform(1.0, 1.05)}


def _universe(n=30, seed=0):
    rng = np.random.default_rng(seed)
    return {f"Q{i:02d}": (_statement(rng), _statement(rng), _statement(rng)) for i in range(n)}


def test_ohlson_coefficients_are_the_published_ones():
    """Ohlson (1980) Table 4, model 1. A transcription error would still look plausible."""
    assert qmj.OHLSON_INTERCEPT == -1.32
    assert qmj.OHLSON_WEIGHTS == {"size": -0.407, "tlta": 6.03, "wcta": -1.43, "clca": 0.0757,
                                  "oeneg": -1.72, "nita": -2.37, "futl": -1.83, "intwo": 0.285,
                                  "chin": -0.521}


def test_rank_z_is_the_papers_standardisation_and_an_outlier_cannot_dominate():
    vals = {f"S{i}": float(i) for i in range(10)}
    z = qmj.rank_z(vals)
    assert abs(np.mean(list(z.values()))) < 1e-12 and abs(np.std(list(z.values())) - 1) < 1e-12
    wild = qmj.rank_z({**vals, "S9": 1e12})            # a data error, not a better company
    assert wild == z


def test_the_null_identical_companies_are_not_put_in_an_order():
    """Nothing distinguishes them, so QMJ must say 'cannot rank', not invent an order."""
    rng = np.random.default_rng(1)
    same = (_statement(rng), _statement(rng), _statement(rng))
    per = {f"Q{i:02d}": qmj.variables(*same) for i in range(20)}
    out = qmj.components(per)
    assert all(v is None for row in out.values() for v in row.values())


def test_too_few_names_or_too_few_variables_is_not_measured():
    """The refusal: below MIN_NAMES there is no cross-section; with under half of a component's
    variables a name has no score for it (never a zero)."""
    small = {s: qmj.variables(*st) for s, st in list(_universe(4).items())}
    assert all(v is None for row in qmj.components(small).values() for v in row.values())
    per = {s: qmj.variables(*st) for s, st in _universe(30).items()}
    per["Q00"] = {**per["Q00"], "gpoa": None, "roe": None, "roa": None, "cfoa": None}
    out = qmj.components(per)
    assert out["Q00"]["qmj_profitability"] is None and out["Q01"]["qmj_profitability"] is not None


@pytest.mark.parametrize("component,change", [
    ("safety", {"long_term_debt": 0.9e10, "total_liabilities": 0.95e10}),     # more leverage
    ("profitability", {"gross_profit": 0.0, "net_income": -0.05e10}),         # less profit
])
def test_each_component_moves_the_right_way(component, change):
    uni = _universe(30, seed=2)
    base = qmj.components({s: qmj.variables(*st) for s, st in uni.items()})
    cur, prev, earl = uni["Q05"]
    worse = {**uni, "Q05": ({**cur, **change}, prev, earl)}
    after = qmj.components({s: qmj.variables(*st) for s, st in worse.items()})
    assert after["Q05"][f"qmj_{component}"] < base["Q05"][f"qmj_{component}"]


def test_dilution_lowers_payout_but_a_bonus_issue_is_not_counted_as_dilution():
    rng = np.random.default_rng(3)
    cur, prev = _statement(rng), _statement(rng)
    prev["shares_outstanding"] = 1e8
    diluted = qmj.variables({**cur, "shares_outstanding": 1.1e8}, prev, None)
    flat = qmj.variables({**cur, "shares_outstanding": 1e8}, prev, None)
    bonus = qmj.variables({**cur, "shares_outstanding": 2e8}, prev, None)      # 1:1 bonus
    assert diluted["eiss"] < flat["eiss"] == 0.0
    assert bonus["eiss"] is None


def test_beta_and_idiosyncratic_volatility():
    """A stock that is exactly twice the index has beta 2 and no idiosyncratic volatility."""
    rng = np.random.default_rng(4)
    idx = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 300)))
    stock = pd.Series(50 * np.cumprod(1 + 2 * idx.pct_change().fillna(0).to_numpy()))
    v = qmj.variables({}, {}, {}, stock, idx)
    assert v["bab"] == pytest.approx(-2.0) and v["ivol"] == pytest.approx(0.0, abs=1e-9)
    short = qmj.variables({}, {}, {}, stock.tail(60), idx.tail(60))
    assert short["bab"] is None and short["ivol"] is None


def test_small_cap_and_beginner_quality_is_qmj_except_for_lenders():
    for profile in (SIZE_PROFILES["small"], BEGINNER):
        assert P.sleeves_for_profile(profile, "Chemicals")["quality"] == qmj.QMJ_SLEEVE
        assert P.sleeves_for_profile(profile, "Banking")["quality"] == P.SECTOR_SLEEVES["banks"]["quality"]
        assert P.sleeves_for_profile(profile, "Chemicals")["value"] == P.sleeves_for_sector("Chemicals")["value"]
    assert P.sleeves_for_profile(SIZE_PROFILES["large"], "Chemicals")["quality"] != qmj.QMJ_SLEEVE
    # A horizon or tilt rebuilds the profile; the QMJ sleeve must survive that.
    rebuilt = P.build_profile(BEGINNER, horizon="positional")
    assert rebuilt.sleeve_overrides == BEGINNER.sleeve_overrides
    assert rebuilt.override_exempt == BEGINNER.override_exempt
