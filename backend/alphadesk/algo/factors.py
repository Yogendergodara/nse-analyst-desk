"""Cross-sectional factor model (spec ALG-5).

Factors are fixed in advance from published literature, not searched over the
data (STAT-4). Scores are sector-neutralised z-scores so a hot sector does not
simply dominate every slot.
"""

from __future__ import annotations

import logging

import numpy as np

from alphadesk.algo.forensics import ForensicReport, run_forensics
from alphadesk.domain.types import FactorScores, IndicatorSet

log = logging.getLogger(__name__)

# Fixed weights, chosen up front. Changing them is a versioned decision.
WEIGHTS = {"momentum": 0.35, "quality": 0.15, "value": 0.15, "low_vol": 0.15, "growth": 0.20}

# How far a forensic finding can move the quality sleeve, in z units. At 2.0
# the worst adjustment (0.3) costs 1.4z - enough to sink a candidate without
# letting one screen dominate a five-factor model.
FORENSIC_PENALTY_SCALE = 2.0

# How much of the quality sleeve is gross profitability rather than ROCE.
# Not 1.0: gross profitability is the better single metric, but ROCE minus
# leverage carries balance-sheet information it does not, and only some of
# the universe will have full statements on any given day.
GROSS_PROFIT_WEIGHT = 0.6


def _ratio(ratios: dict, field: str, default: float) -> float:
    """A fundamental, or its sector-neutral default when it is unmeasured.

    `dict.get(field, default)` is the wrong tool here: it only substitutes
    `default` when `field` is *absent*. The real adapters store an unmeasured
    ratio as the key present with value `None` - that is the whole point of
    the None/0.0 distinction CLAUDE.md draws - so `.get("roce", 15.0)` against
    `{"roce": None, ...}` still returns `None`, and `float(None)` crashed the
    entire cycle for every symbol Yahoo does not cover for that ratio (which is
    most of them for ROCE - "Yahoo has no ROCE" is not an edge case here, it is
    every row). `or default` would be equally wrong in the other direction: a
    real, meaningful `0.0` (no debt, say) is falsy and would be silently
    replaced too.
    """
    value = ratios.get(field)
    return float(value) if value is not None else default


def _zscore(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.array(list(values.values()), dtype=float)
    mean, std = float(arr.mean()), float(arr.std())
    if std < 1e-9:
        return {k: 0.0 for k in values}
    return {k: float(np.clip((v - mean) / std, -3, 3)) for k, v in values.items()}


def _sector_neutralise(raw: dict[str, float], sectors: dict[str, str]) -> dict[str, float]:
    by_sector: dict[str, dict[str, float]] = {}
    for sym, val in raw.items():
        by_sector.setdefault(sectors.get(sym, "UNKNOWN"), {})[sym] = val

    out: dict[str, float] = {}
    for members in by_sector.values():
        # Small sectors have no meaningful internal distribution — z-score globally.
        out.update(_zscore(members) if len(members) >= 5 else {k: 0.0 for k in members})
    return out


def gross_profitability(statement: dict | None) -> float | None:
    """(revenue - COGS) / total assets — Novy-Marx.

    Ranked first among quality metrics in Indian studies, and materially better
    than ROCE for one specific reason: gross profit sits at the top of the
    income statement, above every line management has discretion over.
    Depreciation policy, provisioning and one-off write-offs all move ROCE
    without changing how profitable the business actually is.

    `None` when the statement cannot support it - never 0.0, which would rank a
    company with no filing alongside a genuinely unprofitable one.
    """
    if not statement:
        return None

    revenue = statement.get("revenue")
    assets = statement.get("total_assets")
    if revenue is None or not assets:
        return None

    gross_profit = statement.get("gross_profit")
    if gross_profit is None:
        cogs = statement.get("cogs")
        if cogs is None:
            return None
        gross_profit = float(revenue) - float(cogs)

    try:
        return float(gross_profit) / float(assets)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _quality_raw(symbol: str, ratios: dict, statement: dict | None) -> float:
    """Gross profitability where the statement allows it, ROCE otherwise.

    Both are put on a comparable scale before blending: GP/assets runs roughly
    0 to 0.6, ROCE is a percentage. Mixing them unscaled would let whichever
    stocks happen to have full filings dominate the sleeve.
    """
    roce = _ratio(ratios, "roce", 15.0)
    leverage = 5.0 * _ratio(ratios, "debt_equity", 0.5)
    fallback = roce - leverage

    gp = gross_profitability(statement)
    if gp is None:
        return fallback

    # x100 puts GP/assets on the same percentage scale as ROCE.
    return GROSS_PROFIT_WEIGHT * (gp * 100.0) + (1 - GROSS_PROFIT_WEIGHT) * fallback


def compute(
    indicators: dict[str, IndicatorSet],
    sectors: dict[str, str],
    fundamentals: dict[str, dict] | None = None,
    financials: dict[str, dict] | None = None,
    prior_financials: dict[str, dict] | None = None,
) -> dict[str, FactorScores]:
    """Five sector-neutral sleeves, then an accounting-quality adjustment.

    `financials` carries full statements where the vendor supplies them. When it
    does, the forensic screens run and the quality sleeve is scaled by what they
    find: a high ROCE reported by a company manufacturing its earnings is not
    the same signal as a high ROCE backed by cash.
    """
    fundamentals = fundamentals or {}
    financials = financials or {}
    prior_financials = prior_financials or {}

    momentum_raw = {
        # Without a 52-week high (a recent listing) momentum is the relative strength alone.
        s: (i.rel_strength if i.dist_from_52w_high is None
            else 0.6 * i.rel_strength + 0.4 * i.dist_from_52w_high)
        for s, i in indicators.items()
    }
    low_vol_raw = {s: -i.realised_vol for s, i in indicators.items()}
    quality_raw = {
        s: _quality_raw(s, fundamentals.get(s, {}), financials.get(s))
        for s in indicators
    }
    value_raw = {s: -_ratio(fundamentals.get(s, {}), "pe", 25.0) for s in indicators}
    growth_raw = {s: _ratio(fundamentals.get(s, {}), "rev_growth_yoy", 8.0) for s in indicators}

    mom = _sector_neutralise(momentum_raw, sectors)
    qual = _sector_neutralise(quality_raw, sectors)
    val = _sector_neutralise(value_raw, sectors)
    lvol = _sector_neutralise(low_vol_raw, sectors)
    grw = _sector_neutralise(growth_raw, sectors)

    forensic_reports = forensic_screen(
        list(indicators), financials, prior_financials
    )

    out: dict[str, FactorScores] = {}
    for symbol in indicators:
        fs = FactorScores(
            symbol=symbol,
            momentum=mom.get(symbol, 0.0),
            quality=qual.get(symbol, 0.0),
            value=val.get(symbol, 0.0),
            low_vol=lvol.get(symbol, 0.0),
            growth=grw.get(symbol, 0.0),
        )
        # The forensic adjustment lands on `quality` alone. Applying it to the
        # composite would double-count against momentum and value, which these
        # screens say nothing about.
        #
        # Subtractive, not multiplicative. `quality` is a signed z-score, so
        # scaling it by 0.4 leaves a company sitting at zero completely
        # unpenalised and, worse, *softens* the score of one already at -1.
        # A penalty has to move the score in one direction regardless of where
        # it started.
        report = forensic_reports.get(symbol)
        if report is not None:
            penalty = FORENSIC_PENALTY_SCALE * (1.0 - report.quality_adjustment())
            fs.quality = round(float(np.clip(fs.quality - penalty, -3.0, 3.0)), 4)

        fs.composite = (
            WEIGHTS["momentum"] * fs.momentum
            + WEIGHTS["quality"] * fs.quality
            + WEIGHTS["value"] * fs.value
            + WEIGHTS["low_vol"] * fs.low_vol
            + WEIGHTS["growth"] * fs.growth
        )
        out[symbol] = fs
    return out


def forensic_screen(
    symbols: list[str], financials: dict[str, dict],
    prior_financials: dict[str, dict] | None = None,
    results_dates: dict[str, object] | None = None,
    surprises: dict[str, float] | None = None,
) -> dict[str, ForensicReport]:
    """Run the accounting screens over whatever statements are available.

    Symbols with no statements are simply absent from the result: silence is the
    honest output when there is nothing to check, and inventing a neutral score
    would let a company with no filings rank alongside one that passed.
    """
    prior_financials = prior_financials or {}
    results_dates = results_dates or {}
    surprises = surprises or {}
    reports: dict[str, ForensicReport] = {}

    for symbol in symbols:
        current = financials.get(symbol)
        if not current:
            continue
        try:
            reports[symbol] = run_forensics(
                symbol, current, prior_financials.get(symbol),
                results_date=results_dates.get(symbol),
                # None when the surprise was not measured - never a default 0.0,
                # which would read as "met expectations".
                sue=surprises.get(symbol),
            )
        except Exception as exc:
            # One malformed filing must not cost the whole universe its screen.
            log.warning("forensics failed for %s (%s) - skipping", symbol, exc)

    return reports


def forensic_vetoes(reports: dict[str, ForensicReport]) -> dict[str, str]:
    """Symbols where two independent screens agree something is wrong."""
    return {s: r.veto for s, r in reports.items() if r.veto}
