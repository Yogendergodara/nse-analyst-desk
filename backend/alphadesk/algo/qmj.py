"""Quality minus junk: the quality sleeve of `size.small` and `preset.beginner` (H23, N6).

Asness, Frazzini & Pedersen (2019), "Quality minus junk", Review of Accounting Studies 24:34-112.
Quality is four components, each built the paper's way:

* every variable is turned into a cross-sectional RANK, and the rank into a z-score,
  z(x) = (rank(x) - mean rank) / sd(rank), so one extreme filing cannot dominate;
* a component is the rank-z of the mean of its variables' rank-z;
* the profile scorer then weights the four components equally inside the quality sleeve, which is
  the paper's Quality = z(Profitability + Growth + Safety + Payout).

Only what the feeds carry is measured. Where this departs from the paper, it says so here and in
`DEVIATIONS`; nothing is filled with a default.

| component | variables measured | paper's variables not measured |
|---|---|---|
| profitability | GPOA, ROE, ROA, CFOA, GMAR, ACC | - |
| growth | 2-year change in GPOA, ROE, ROA, CFOA, GMAR | (the paper uses 5 years) |
| safety | BAB (-beta), IVOL, LEV, Ohlson O, Altman Z | EVOL: needs 5 years of ROE |
| payout | EISS, DISS | NPOP: needs 5 years of dividends and buybacks |

The name is the paper's and so are the formulas; the weights inside each component are the paper's
(equal); nothing here was fitted to any data.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from alphadesk.algo import forensics
from alphadesk.algo import profiles as P

COMPONENTS = ("profitability", "growth", "safety", "payout")
VARIABLES: dict[str, tuple[str, ...]] = {
    "profitability": ("gpoa", "roe", "roa", "cfoa", "gmar", "acc"),
    "growth": ("d_gpoa", "d_roe", "d_roa", "d_cfoa", "d_gmar"),
    "safety": ("bab", "ivol", "lev", "o_score", "z_score"),
    "payout": ("eiss", "diss"),
}
UNMEASURED = {
    "evol": "earnings volatility needs 5 years of ROE; Yahoo serves 3 annual statements",
    "npop": "net payout over profits needs 5 years of dividends and buybacks; no feed has buybacks",
}
DEVIATIONS = {
    "cfoa": "operating cash flow / assets: the paper subtracts capex, which no feed carries",
    "acc": "working capital includes cash and short-term debt: no feed separates them",
    "growth": "change over 2 years (current vs the statement two years back), not 5",
    "bab": "OLS beta of daily returns on the index over the last year, not the paper's "
           "1-year correlation x 5-year volatility",
    "lev": "long-term debt / assets: no feed carries short-term debt",
    "o_score": "funds from operations = net income + depreciation; the size term's GNP deflator is "
               "omitted, which shifts every name equally and so does not change a rank",
    "diss": "change in long-term debt / last year's assets, not the paper's log change, which is "
            "undefined for a company with no debt",
}

# Fewer measured names than this and a rank says nothing: the variable is not ranked at all.
MIN_NAMES = 5
# A component is scored only when at least half of its variables were measured for the name.
MIN_SHARE = 0.5
# A share count that grew by a quarter or more, or shrank by a fifth or more, in one year is almost
# always a split, bonus or consolidation; real issuance that large exists (QIP, rights) but cannot be
# told apart from the statement alone, so EISS is not measured rather than calling it dilution.
SHARE_RATIO_BOUNDS = (0.8, 1.25)
# A year of daily returns, and at least half of it, for beta and idiosyncratic volatility.
RETURN_WINDOW = 252
RETURN_MIN = 126

# Ohlson (1980), "Financial ratios and the probabilistic prediction of bankruptcy", J. Accounting
# Research 18(1), Table 4, model 1 (one year ahead).
OHLSON_INTERCEPT = -1.32
OHLSON_WEIGHTS = {
    "size": -0.407, "tlta": 6.03, "wcta": -1.43, "clca": 0.0757, "oeneg": -1.72,
    "nita": -2.37, "futl": -1.83, "intwo": 0.285, "chin": -0.521,
}

P.FEATURES.update({f"qmj_{c}": P.Feature(f"qmj_{c}", True) for c in COMPONENTS})
QMJ_SLEEVE: dict[str, float] = {f"qmj_{c}": 0.25 for c in COMPONENTS}
# Leverage, the O-score and the Z-score mean nothing for a lender (debt is its raw material), so
# banks and holding companies keep their own quality sleeve.
EXEMPT_GROUPS = frozenset({"banks", "holding"})


def _f(x: object) -> float | None:
    try:
        v = float(x)                                                      # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _div(n: object, d: object, positive: bool = True) -> float | None:
    a, b = _f(n), _f(d)
    if a is None or b is None or b == 0 or (positive and b < 0):
        return None
    return a / b


def ohlson_o(current: Mapping | None, previous: Mapping | None) -> float | None:
    """Ohlson's O-score; higher is closer to bankruptcy. None when any input is missing."""
    st, pr = current or {}, previous or {}
    ta, tl = _f(st.get("total_assets")), _f(st.get("total_liabilities"))
    ca, cl = _f(st.get("current_assets")), _f(st.get("current_liabilities"))
    ni, dep, ni_prev = _f(st.get("net_income")), _f(st.get("depreciation")), _f(pr.get("net_income"))
    if None in (ta, tl, ca, cl, ni, dep, ni_prev) or ta <= 0 or tl <= 0 or ca <= 0:
        return None
    denom = abs(ni) + abs(ni_prev)
    x = {
        "size": math.log(ta), "tlta": tl / ta, "wcta": (ca - cl) / ta, "clca": cl / ca,
        "oeneg": 1.0 if tl > ta else 0.0, "nita": ni / ta, "futl": (ni + dep) / tl,
        "intwo": 1.0 if ni < 0 and ni_prev < 0 else 0.0,
        "chin": (ni - ni_prev) / denom if denom > 0 else 0.0,
    }
    return OHLSON_INTERCEPT + sum(OHLSON_WEIGHTS[k] * v for k, v in x.items())


def _beta_ivol(close: pd.Series | None, bench: pd.Series | None) -> tuple[float | None, float | None]:
    if close is None or bench is None:
        return None, None
    r = pd.concat([close.pct_change(), bench.pct_change()], axis=1, join="inner").dropna()
    r = r.tail(RETURN_WINDOW)
    if len(r) < RETURN_MIN:
        return None, None
    y, x = r.iloc[:, 0].to_numpy(), r.iloc[:, 1].to_numpy()
    vx = float(np.var(x))
    if vx == 0:
        return None, None
    beta = float(np.cov(y, x, bias=True)[0, 1] / vx)
    resid = y - (y.mean() - beta * x.mean()) - beta * x
    return beta, float(np.std(resid) * math.sqrt(252))


def variables(current: Mapping | None, previous: Mapping | None, earlier: Mapping | None,
              close: pd.Series | None = None, bench: pd.Series | None = None) -> dict[str, float | None]:
    """One company's QMJ variables, signed so that higher is better quality. None = not measured."""
    st, pr, ea = current or {}, previous or {}, earlier or {}
    ta, rev, gp = st.get("total_assets"), st.get("revenue"), st.get("gross_profit")
    ni, cfo, be = st.get("net_income"), st.get("cash_flow_ops"), st.get("total_equity")
    out: dict[str, float | None] = {
        "gpoa": _div(gp, ta), "roe": _div(ni, be), "roa": _div(ni, ta), "cfoa": _div(cfo, ta),
        "gmar": _div(gp, rev),
    }
    wc, wc_prev = (_f(st.get("current_assets")), _f(st.get("current_liabilities"))), \
        (_f(pr.get("current_assets")), _f(pr.get("current_liabilities")))
    dep = _f(st.get("depreciation"))
    if None not in wc and None not in wc_prev and dep is not None:
        d_wc = (wc[0] - wc[1]) - (wc_prev[0] - wc_prev[1])
        out["acc"] = _div(-(d_wc - dep), ta)
    else:
        out["acc"] = None

    def change(num_now: object, num_then: object, scale: object) -> float | None:
        a, b = _f(num_now), _f(num_then)
        return None if a is None or b is None else _div(a - b, scale)

    out["d_gpoa"] = change(gp, ea.get("gross_profit"), ea.get("total_assets"))
    out["d_roe"] = change(ni, ea.get("net_income"), ea.get("total_equity"))
    out["d_roa"] = change(ni, ea.get("net_income"), ea.get("total_assets"))
    out["d_cfoa"] = change(cfo, ea.get("cash_flow_ops"), ea.get("total_assets"))
    out["d_gmar"] = change(gp, ea.get("gross_profit"), ea.get("revenue"))

    beta, ivol = _beta_ivol(close, bench)
    out["bab"] = None if beta is None else -beta
    out["ivol"] = None if ivol is None else -ivol
    lev = _div(st.get("long_term_debt"), ta)
    out["lev"] = None if lev is None else -lev
    o = ohlson_o(st, pr)
    out["o_score"] = None if o is None else -o
    z = forensics.altman_z_score(dict(st), variant="original") if st else None
    out["z_score"] = None if z is None or z.missing else z.z

    sh, sh_prev = _f(st.get("shares_outstanding")), _f(pr.get("shares_outstanding"))
    ratio = _div(sh, sh_prev)
    lo, hi = SHARE_RATIO_BOUNDS
    out["eiss"] = None if ratio is None or ratio <= 0 or not lo < ratio < hi else -math.log(ratio)
    debt_change = change(st.get("long_term_debt"), pr.get("long_term_debt"), pr.get("total_assets"))
    out["diss"] = None if debt_change is None else -debt_change
    return out


def rank_z(values: Mapping[str, float | None]) -> dict[str, float]:
    """The paper's z(x): cross-sectional rank, standardised. Names not measured are absent. Empty
    when fewer than MIN_NAMES are measured or every value is the same (there is no order)."""
    known = pd.Series({s: v for s, v in values.items() if v is not None and math.isfinite(v)},
                      dtype=float)
    if len(known) < MIN_NAMES:
        return {}
    ranks = known.rank(method="average")
    sd = float(ranks.std(ddof=0))
    if sd == 0:
        return {}
    return {s: float(v) for s, v in ((ranks - ranks.mean()) / sd).items()}


def components(per_symbol: Mapping[str, Mapping[str, float | None]]) -> dict[str, dict[str, float | None]]:
    """`qmj_<component>` per symbol over this cross-section. None when the name has fewer than half
    of a component's variables measured, or the component cannot be ranked."""
    symbols = list(per_symbol)
    z_by_var = {v: rank_z({s: per_symbol[s].get(v) for s in symbols})
                for vs in VARIABLES.values() for v in vs}
    out: dict[str, dict[str, float | None]] = {s: {} for s in symbols}
    for comp, vs in VARIABLES.items():
        mean: dict[str, float | None] = {}
        for s in symbols:
            have = [z_by_var[v][s] for v in vs if s in z_by_var[v]]
            mean[s] = float(np.mean(have)) if len(have) >= MIN_SHARE * len(vs) else None
        z = rank_z(mean)
        for s in symbols:
            out[s][f"qmj_{comp}"] = z.get(s)
    return out


def qmj_features(statements: Mapping[str, tuple[Mapping | None, Mapping | None, Mapping | None]],
                 closes: Mapping[str, pd.Series], bench: pd.Series | None) -> dict[str, dict[str, float | None]]:
    """The four components for every symbol in the set. `statements` maps a symbol to its (current,
    previous, earlier) filed statements; any may be None."""
    per = {s: variables(*statements.get(s, (None, None, None)), closes.get(s), bench)
           for s in closes}
    return components(per)
