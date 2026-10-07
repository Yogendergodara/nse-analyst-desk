"""Accounting quality and distress screens.

The Fundamental Analyst scored on ratios alone — P/E, ROCE, debt/equity — with no
view on whether the accounts producing those ratios were trustworthy. In Indian
smallcaps that is the wrong thing to be missing: the ratios look best right
before they turn out to be fiction.

Four decades-old, independently validated screens, none of which needs anything
we do not already ingest:

  Piotroski F-Score   9-point fundamental quality (1 = weak, 9 = strong)
  Altman Z-Score      bankruptcy risk, emerging-market variant by default
  Beneish M-Score     earnings-manipulation likelihood
  Sloan accruals      how much of reported profit is not cash

Plus post-earnings announcement drift, which the engine ignored entirely despite
being one of the most durable anomalies in the literature.

All are deterministic. None involves a model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import numpy as np

log = logging.getLogger(__name__)


def _safe(numerator: float | None, denominator: float | None,
          default: float = 0.0) -> float:
    """Ratios on filing data hit zeroes and nulls constantly."""
    try:
        if numerator is None or denominator is None or abs(denominator) < 1e-9:
            return default
        return float(numerator) / float(denominator)
    except (TypeError, ValueError, ZeroDivisionError):
        return default


# ===========================================================================
# Piotroski F-Score
# ===========================================================================


@dataclass
class FScore:
    score: int
    signals: dict[str, bool]
    missing: list[str] = field(default_factory=list)

    @property
    def grade(self) -> str:
        if self.score >= 8:
            return "strong"
        if self.score >= 6:
            return "solid"
        if self.score >= 4:
            return "mixed"
        return "weak"

    @property
    def usable(self) -> bool:
        """Below six inputs the score is not comparable to a real one."""
        return len(self.missing) <= 3

    def to_dict(self) -> dict:
        return {
            "f_score": self.score, "grade": self.grade, "usable": self.usable,
            "signals": self.signals, "missing_inputs": self.missing,
        }


def piotroski_f_score(current: dict, previous: dict) -> FScore:
    """Nine binary tests across profitability, leverage and efficiency.

    A cheap stock with an F-Score of 2 is cheap for a reason. This is the
    distinction our single `quality` factor could not draw.
    """
    signals: dict[str, bool] = {}
    missing: list[str] = []

    def need(source: dict, *keys: str) -> bool:
        absent = [k for k in keys if source.get(k) is None]
        missing.extend(absent)
        return not absent

    # --- profitability (4)
    if need(current, "net_income", "total_assets"):
        roa = _safe(current["net_income"], current["total_assets"])
        signals["positive_roa"] = roa > 0
    if need(current, "cash_flow_ops"):
        signals["positive_operating_cash_flow"] = float(current["cash_flow_ops"]) > 0
    if need(current, "net_income", "total_assets") and need(
        previous, "net_income", "total_assets"
    ):
        signals["improving_roa"] = (
            _safe(current["net_income"], current["total_assets"])
            > _safe(previous["net_income"], previous["total_assets"])
        )
    if need(current, "cash_flow_ops", "net_income"):
        # Cash exceeding profit is the healthy direction: profit that is not
        # cash is the classic precursor to a restatement.
        signals["cash_exceeds_profit"] = (
            float(current["cash_flow_ops"]) > float(current["net_income"])
        )

    # --- leverage and liquidity (3)
    if need(current, "long_term_debt", "total_assets") and need(
        previous, "long_term_debt", "total_assets"
    ):
        signals["falling_leverage"] = (
            _safe(current["long_term_debt"], current["total_assets"])
            < _safe(previous["long_term_debt"], previous["total_assets"])
        )
    if need(current, "current_assets", "current_liabilities") and need(
        previous, "current_assets", "current_liabilities"
    ):
        signals["improving_liquidity"] = (
            _safe(current["current_assets"], current["current_liabilities"])
            > _safe(previous["current_assets"], previous["current_liabilities"])
        )
    if need(current, "shares_outstanding") and need(previous, "shares_outstanding"):
        signals["no_dilution"] = (
            float(current["shares_outstanding"]) <= float(previous["shares_outstanding"])
        )

    # --- operating efficiency (2)
    if need(current, "gross_profit", "revenue") and need(previous, "gross_profit", "revenue"):
        signals["improving_margin"] = (
            _safe(current["gross_profit"], current["revenue"])
            > _safe(previous["gross_profit"], previous["revenue"])
        )
    if need(current, "revenue", "total_assets") and need(previous, "revenue", "total_assets"):
        signals["improving_asset_turnover"] = (
            _safe(current["revenue"], current["total_assets"])
            > _safe(previous["revenue"], previous["total_assets"])
        )

    return FScore(
        score=sum(1 for passed in signals.values() if passed),
        signals=signals,
        missing=sorted(set(missing)),
    )


# ===========================================================================
# Altman Z-Score
# ===========================================================================


@dataclass
class ZScore:
    z: float
    variant: str
    components: dict[str, float]
    missing: list[str] = field(default_factory=list)

    @property
    def zone(self) -> str:
        # Emerging-market Z'' uses different cut-offs from the original.
        if self.variant == "emerging":
            if self.z > 5.85:
                return "safe"
            return "grey" if self.z > 4.15 else "distress"
        if self.z > 2.99:
            return "safe"
        return "grey" if self.z > 1.81 else "distress"

    @property
    def distressed(self) -> bool:
        return self.zone == "distress"

    def to_dict(self) -> dict:
        return {
            "z_score": round(self.z, 3), "zone": self.zone, "variant": self.variant,
            "distressed": self.distressed, "components": self.components,
            "missing_inputs": self.missing,
        }


def altman_z_score(financials: dict, variant: str = "emerging") -> ZScore:
    """Bankruptcy risk.

    Defaults to the **emerging-market Z''**, which drops the sales-to-assets term
    and re-weights the rest. The original 1968 model was fitted on US
    manufacturers and systematically misclassifies Indian service and
    asset-light businesses.
    """
    required = ["total_assets", "current_assets", "current_liabilities",
                "retained_earnings", "ebit", "total_liabilities"]
    if variant == "original":
        required += ["market_cap", "revenue"]

    missing = [k for k in required if financials.get(k) is None]
    if missing:
        return ZScore(z=0.0, variant=variant, components={}, missing=missing)

    assets = float(financials["total_assets"])
    working_capital = (
        float(financials["current_assets"]) - float(financials["current_liabilities"])
    )

    x1 = _safe(working_capital, assets)
    x2 = _safe(financials["retained_earnings"], assets)
    x3 = _safe(financials["ebit"], assets)

    if variant == "emerging":
        x4 = _safe(financials.get("book_equity", financials.get("total_equity")),
                   financials["total_liabilities"])
        z = 3.25 + 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
        components = {"working_capital_ratio": round(x1, 4),
                      "retained_earnings_ratio": round(x2, 4),
                      "ebit_ratio": round(x3, 4), "equity_to_liabilities": round(x4, 4)}
    else:
        x4 = _safe(financials["market_cap"], financials["total_liabilities"])
        x5 = _safe(financials["revenue"], assets)
        z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
        components = {"working_capital_ratio": round(x1, 4),
                      "retained_earnings_ratio": round(x2, 4),
                      "ebit_ratio": round(x3, 4), "market_to_liabilities": round(x4, 4),
                      "asset_turnover": round(x5, 4)}

    return ZScore(z=float(z), variant=variant, components=components)


# ===========================================================================
# Year-on-year changes (H17, preset.turnaround)
# ===========================================================================

# Fewer comparable signals than this and the F-score is not comparable to a real one (the same
# line `FScore.usable` draws: at most three of nine missing).
F_DELTA_MIN_SIGNALS = 6


def piotroski_delta(current: dict | None, previous: dict | None,
                    earlier: dict | None) -> int | None:
    """F-score of the latest year minus the F-score of the year before.

    The F-score of a year compares it with the year before it, so a change in the F-score needs
    THREE annual statements. Counted over the signals measured in both years, so an input that is
    missing in one year is not read as a signal lost. None when any statement is missing or fewer
    than `F_DELTA_MIN_SIGNALS` signals are comparable.
    """
    if not current or not previous or not earlier:
        return None
    now = piotroski_f_score(current, previous)
    before = piotroski_f_score(previous, earlier)
    common = set(now.signals) & set(before.signals)
    if len(common) < F_DELTA_MIN_SIGNALS:
        return None
    return sum(now.signals[k] for k in common) - sum(before.signals[k] for k in common)


def _comparable_z(statement: dict | None, variant: str) -> ZScore | None:
    if not statement:
        return None
    z = altman_z_score(statement, variant)
    # A missing input gives z=0.0 as a placeholder; missing equity silently zeroes one term.
    if z.missing or (variant == "emerging" and statement.get("book_equity") is None
                     and statement.get("total_equity") is None):
        return None
    return z


def altman_delta(current: dict | None, previous: dict | None,
                 variant: str = "emerging") -> float | None:
    """Change in Altman Z between the two statements; None unless both are fully measured."""
    now, before = _comparable_z(current, variant), _comparable_z(previous, variant)
    return None if now is None or before is None else now.z - before.z


def altman_leaving_distress(current: dict | None, previous: dict | None,
                            variant: str = "emerging") -> tuple[bool | None, ZScore | None, ZScore | None]:
    """(in distress last year and not this year, this year's Z, last year's Z); None if either
    year cannot be measured."""
    now, before = _comparable_z(current, variant), _comparable_z(previous, variant)
    if now is None or before is None:
        return None, now, before
    return before.distressed and not now.distressed, now, before


# ===========================================================================
# Beneish M-Score
# ===========================================================================

BENEISH_THRESHOLD = -1.78

M_WEIGHTS = {
    "dsri": 0.920, "gmi": 0.528, "aqi": 0.404, "sgi": 0.892,
    "depi": 0.115, "sgai": -0.172, "tata": 4.679, "lvgi": -0.327,
}
M_INTERCEPT = -4.84


@dataclass
class MScore:
    m: float
    indices: dict[str, float]
    missing: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return self.m > BENEISH_THRESHOLD

    @property
    def severity(self) -> str:
        if self.m > -1.30:
            return "high"
        if self.m > BENEISH_THRESHOLD:
            return "elevated"
        return "normal"

    @property
    def drivers(self) -> list[str]:
        """Which components pushed the score up. The number alone is not useful."""
        contributions = {
            name: M_WEIGHTS[name] * (value - 1.0)
            for name, value in self.indices.items()
            if name in M_WEIGHTS and name != "tata"
        }
        if "tata" in self.indices:
            contributions["tata"] = M_WEIGHTS["tata"] * self.indices["tata"]
        return [
            name for name, value in
            sorted(contributions.items(), key=lambda kv: -kv[1]) if value > 0.05
        ][:3]

    def to_dict(self) -> dict:
        return {
            "m_score": round(self.m, 3), "flagged": self.flagged,
            "severity": self.severity, "threshold": BENEISH_THRESHOLD,
            "top_drivers": self.drivers, "indices": self.indices,
            "missing_inputs": self.missing,
            "note": (
                "a flag is a reason to look harder, not a finding of fraud - "
                "the model has a material false-positive rate"
            ),
        }


def beneish_m_score(current: dict, previous: dict) -> MScore:
    """Eight ratios comparing this year's accounts to last year's.

    The pattern it detects is receivables and assets growing faster than sales
    while margins fall and accruals rise — earnings being manufactured rather
    than earned.
    """
    required = ["revenue", "receivables", "gross_profit", "total_assets",
                "current_assets", "net_ppe", "depreciation", "sga",
                "net_income", "cash_flow_ops", "total_liabilities"]
    missing = sorted({
        f"{period}.{key}"
        for period, source in (("current", current), ("previous", previous))
        for key in required if source.get(key) is None
    })
    if missing:
        return MScore(m=0.0, indices={}, missing=missing)

    # Days sales in receivables: receivables outrunning sales
    dsri = _safe(
        _safe(current["receivables"], current["revenue"]),
        _safe(previous["receivables"], previous["revenue"]), 1.0,
    )
    # Gross margin index: >1 means margins deteriorated
    gmi = _safe(
        _safe(previous["gross_profit"], previous["revenue"]),
        _safe(current["gross_profit"], current["revenue"]), 1.0,
    )

    def soft_assets(source: dict) -> float:
        return 1 - _safe(
            float(source["current_assets"]) + float(source["net_ppe"]),
            source["total_assets"],
        )

    aqi = _safe(soft_assets(current), soft_assets(previous), 1.0)
    sgi = _safe(current["revenue"], previous["revenue"], 1.0)

    def depreciation_rate(source: dict) -> float:
        return _safe(
            source["depreciation"],
            float(source["depreciation"]) + float(source["net_ppe"]),
        )

    depi = _safe(depreciation_rate(previous), depreciation_rate(current), 1.0)
    sgai = _safe(
        _safe(current["sga"], current["revenue"]),
        _safe(previous["sga"], previous["revenue"]), 1.0,
    )
    lvgi = _safe(
        _safe(current["total_liabilities"], current["total_assets"]),
        _safe(previous["total_liabilities"], previous["total_assets"]), 1.0,
    )
    # Total accruals to total assets: the single heaviest term in the model
    tata = _safe(
        float(current["net_income"]) - float(current["cash_flow_ops"]),
        current["total_assets"],
    )

    indices = {"dsri": dsri, "gmi": gmi, "aqi": aqi, "sgi": sgi,
               "depi": depi, "sgai": sgai, "tata": tata, "lvgi": lvgi}

    m = M_INTERCEPT + sum(M_WEIGHTS[name] * value for name, value in indices.items())
    return MScore(m=float(m), indices={k: round(v, 4) for k, v in indices.items()})


# ===========================================================================
# Sloan accruals
# ===========================================================================


@dataclass
class AccrualsQuality:
    ratio: float
    decile_hint: str
    cash_conversion: float

    @property
    def poor(self) -> bool:
        return self.ratio > 0.10

    def to_dict(self) -> dict:
        return {
            "accruals_ratio": round(self.ratio, 4),
            "cash_conversion": round(self.cash_conversion, 3),
            "quality": self.decile_hint, "poor_quality": self.poor,
            "note": "high accruals predict lower future returns (Sloan, 1996)",
        }


def accruals_ratio(net_income: float, cash_flow_ops: float,
                   total_assets: float) -> AccrualsQuality:
    """How much of reported profit is not cash.

    Two companies with identical earnings are not equivalent if one collected
    the money and the other booked a receivable.
    """
    ratio = _safe(net_income - cash_flow_ops, total_assets)
    conversion = _safe(cash_flow_ops, net_income, 0.0)

    if ratio > 0.15:
        hint = "very poor"
    elif ratio > 0.10:
        hint = "poor"
    elif ratio > 0.05:
        hint = "average"
    else:
        hint = "good"

    return AccrualsQuality(ratio=ratio, decile_hint=hint, cash_conversion=conversion)


# ===========================================================================
# Other income: how much of EBIT the operations did not earn
# ===========================================================================

# Yahoo's "EBIT" is pre-tax profit plus interest expense, so it carries interest income and
# one-off gains (fair-value gains on investments, asset sales). Its "Operating Income" does not.
# For NAUKRI (FY2026) EBIT is Rs 2,149 crore against operating income of Rs 1,066 crore: the
# EBIT margin reads 65%, the operating margin 32%. Flagged, not corrected: the rows say so.
# Declared before looking at any company: at a quarter of operating profit, the EBIT-based
# margin overstates the operations by a quarter or more. Not fitted. The text attributes the figures
# to Yahoo's statement: on 2026-10-05 it flagged 29 of 159 measured names, and some (TMPV, an
# operating loss of Rs 28,363 crore beside a positive EBIT) look like the vendor's line items, not
# the company's other income. The flag says what the feed shows, never what the company did.
OTHER_INCOME_FLAG_SHARE = 0.25


def other_income_share(statement: dict | None) -> float | None:
    """(EBIT - operating income) / operating income, from the same filed statement.

    None when either is missing (not measured, never 0.0) or operating income is not positive (a
    share of a loss is not a number; `other_income_flag` handles that case)."""
    st = statement or {}
    ebit, operating = st.get("ebit"), st.get("operating_income")
    if not isinstance(ebit, (int, float)) or not isinstance(operating, (int, float)):
        return None
    if not np.isfinite(ebit) or not np.isfinite(operating) or operating <= 0:
        return None
    return (float(ebit) - float(operating)) / float(operating)


def other_income_flag(statement: dict | None) -> str | None:
    """A row flag when other income is a large share of operating profit, or when EBIT is positive
    only because of it. None when nothing is wrong OR when it cannot be measured (the mock and
    many filings carry no operating-income line)."""
    st = statement or {}
    ebit, operating = st.get("ebit"), st.get("operating_income")
    if not isinstance(ebit, (int, float)) or not isinstance(operating, (int, float)):
        return None
    if not np.isfinite(ebit) or not np.isfinite(operating):
        return None
    if operating <= 0 < ebit:
        return ("other income: Yahoo's statement shows an operating loss but a positive EBIT; "
                "the profit is non-operating (scores here use operating income, so it does not "
                "lift them)")
    share = other_income_share(st)
    if share is not None and share >= OTHER_INCOME_FLAG_SHARE:
        return (f"other income is {share:.0%} of operating profit (Yahoo: EBIT minus operating "
                "income); scores here use operating income, but a quoted EBIT margin includes it")
    return None


# ===========================================================================
# Post-earnings announcement drift
# ===========================================================================

PEAD_WINDOW_DAYS = 60


@dataclass
class EarningsDrift:
    # None means the surprise was never measured (too little history, or a
    # missing figure) - "unassessed", which is not the same claim as "no drift".
    sue: float | None
    days_since_results: int
    in_drift_window: bool
    direction: str          # positive | negative | none (measured, flat) | unassessed
    strength: float | None

    def to_dict(self) -> dict:
        return {
            "sue": None if self.sue is None else round(self.sue, 3),
            "days_since_results": self.days_since_results,
            "in_drift_window": self.in_drift_window, "direction": self.direction,
            "strength": None if self.strength is None else round(self.strength, 3),
            "note": (
                "prices under-react to earnings surprises and drift for roughly a "
                "quarter (Bernard & Thomas, 1989)"
            ),
        }


def standardised_unexpected_earnings(
    actual: float | None, expected: float | None, surprise_history: list[float]
) -> float | None:
    """SUE: the surprise measured in its own historical standard deviations.

    A ₹2 crore beat means nothing without knowing whether this company usually
    beats by ₹0.1 crore or ₹20 crore.

    Returns None - not 0.0 - when it cannot be measured: a missing figure, under
    four quarters of history, or no historical spread to divide by. 0.0 would
    read as "measured, and the company met expectations".
    """
    if actual is None or expected is None:
        return None
    if len(surprise_history) < 4:
        return None
    deviation = float(np.std(surprise_history))
    if deviation < 1e-9:
        return None
    return (actual - expected) / deviation


def earnings_drift_signal(
    sue: float | None, results_date: date | datetime | None, now: date | datetime | None = None,
    window_days: int = PEAD_WINDOW_DAYS,
) -> EarningsDrift:
    """Score the drift window following a results announcement."""
    if results_date is None:
        return EarningsDrift(sue, 9_999, False, "none" if sue is not None else "unassessed",
                             0.0 if sue is not None else None)

    if isinstance(results_date, datetime):
        results_date = results_date.date()
    now_date = now or datetime.now(timezone.utc).date()
    if isinstance(now_date, datetime):
        now_date = now_date.date()

    elapsed = (now_date - results_date).days
    in_window = 0 <= elapsed <= window_days

    if sue is None:
        return EarningsDrift(None, elapsed, in_window, "unassessed", None)

    if not in_window or abs(sue) < 0.5:
        return EarningsDrift(sue, elapsed, in_window, "none", 0.0)

    # Drift decays across the window rather than stopping at its edge.
    decay = max(0.0, 1 - elapsed / window_days)
    strength = min(1.0, abs(sue) / 3) * decay
    return EarningsDrift(
        sue=sue, days_since_results=elapsed, in_drift_window=True,
        direction="positive" if sue > 0 else "negative", strength=strength,
    )


# ===========================================================================
# Combined view
# ===========================================================================


@dataclass
class ForensicReport:
    symbol: str
    f_score: FScore | None = None
    z_score: ZScore | None = None
    m_score: MScore | None = None
    accruals: AccrualsQuality | None = None
    drift: EarningsDrift | None = None

    @property
    def red_flags(self) -> list[str]:
        flags = []
        if self.m_score and self.m_score.flagged:
            flags.append(
                f"Beneish M-Score {self.m_score.m:.2f} above {BENEISH_THRESHOLD} "
                f"(driven by {', '.join(self.m_score.drivers) or 'multiple terms'})"
            )
        if self.z_score and self.z_score.distressed:
            flags.append(
                f"Altman Z-Score {self.z_score.z:.2f} in the distress zone"
            )
        if self.f_score and self.f_score.usable and self.f_score.score <= 3:
            flags.append(f"Piotroski F-Score {self.f_score.score}/9 - weak fundamentals")
        if self.accruals and self.accruals.poor:
            flags.append(
                f"accruals ratio {self.accruals.ratio:.2f} - much of the profit is not cash"
            )
        return flags

    @property
    def veto(self) -> str | None:
        """A hard veto only where two independent screens agree.

        Any single screen has a real false-positive rate; requiring agreement
        keeps this from quietly deleting half the smallcap universe.
        """
        serious = 0
        if self.m_score and self.m_score.severity == "high":
            serious += 1
        if self.z_score and self.z_score.distressed:
            serious += 1
        if self.accruals and self.accruals.ratio > 0.15:
            serious += 1

        if serious >= 2:
            return (
                "accounting quality: "
                + "; ".join(self.red_flags[:2])
                + " - two independent screens agree"
            )
        return None

    def quality_adjustment(self) -> float:
        """A bounded multiplier for the fundamental factor score."""
        adjustment = 1.0
        if self.f_score and self.f_score.usable:
            adjustment *= 0.7 + 0.06 * self.f_score.score        # 0.7 .. 1.24
        if self.m_score and self.m_score.flagged:
            adjustment *= 0.75
        if self.z_score and self.z_score.distressed:
            adjustment *= 0.7
        if self.accruals and self.accruals.poor:
            adjustment *= 0.85
        return round(max(0.3, min(1.3, adjustment)), 4)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "f_score": self.f_score.to_dict() if self.f_score else None,
            "z_score": self.z_score.to_dict() if self.z_score else None,
            "m_score": self.m_score.to_dict() if self.m_score else None,
            "accruals": self.accruals.to_dict() if self.accruals else None,
            "earnings_drift": self.drift.to_dict() if self.drift else None,
            "red_flags": self.red_flags, "veto": self.veto,
            "quality_adjustment": self.quality_adjustment(),
        }


def run_forensics(symbol: str, current: dict, previous: dict | None = None,
                  results_date: date | None = None, sue: float | None = None) -> ForensicReport:
    """Every screen that the available data supports, skipping the rest."""
    report = ForensicReport(symbol=symbol)

    if previous:
        report.f_score = piotroski_f_score(current, previous)
        m = beneish_m_score(current, previous)
        report.m_score = m if not m.missing else None

    z = altman_z_score(current)
    report.z_score = z if not z.missing else None

    if all(current.get(k) is not None
           for k in ("net_income", "cash_flow_ops", "total_assets")):
        report.accruals = accruals_ratio(
            float(current["net_income"]), float(current["cash_flow_ops"]),
            float(current["total_assets"]),
        )

    if results_date:
        report.drift = earnings_drift_signal(sue, results_date)

    return report
