"""Classify live market cap into AMFI's size bands (H9).

An approximation, stated rather than hidden: AMFI ranks by the six-month AVERAGE market cap of
every listed company; this compares a company's CURRENT market cap with the two cut-off values
from the latest AMFI list. Near a boundary the two can disagree.
"""

from __future__ import annotations

from datetime import date

from alphadesk.data.size_bands import (
    EXPIRE_AFTER_DAYS, WARN_AFTER_DAYS, SizeCutoffs, load_cutoffs,
)
from alphadesk.services.query_reader import SizeBands

_INR_PER_CRORE = 1e7
_default: SizeCutoffs | None | bool = False        # False = not loaded yet


def default_cutoffs() -> SizeCutoffs | None:
    global _default
    if _default is False:
        _default = load_cutoffs()
    return _default


def market_cap_in_crore(adapter, raw: float | None) -> float | None:
    """A feed's market cap in Rs crore. The unit is declared by the adapter, never guessed.

    yfinance reports rupees and the mock reports crore; treating one as the other is a 10^7
    error in every size band, so an adapter that does not declare its unit is not classified.
    """
    unit = getattr(adapter, "MARKET_CAP_INR_PER_UNIT", None)
    if unit is None or raw is None:
        return None
    return float(raw) * float(unit) / _INR_PER_CRORE


class AmfiSizeBands(SizeBands):
    def __init__(self, cutoffs: SizeCutoffs | None, market_caps: dict[str, float | None],
                 today: date | None = None) -> None:
        self.cutoffs = cutoffs
        self.market_caps = market_caps
        self.today = today or date.today()

    @property
    def age_days(self) -> int | None:
        return None if self.cutoffs is None else (self.today - self.cutoffs.list_date).days

    @property
    def available(self) -> bool:                       # type: ignore[override]
        return self.cutoffs is not None and self.age_days <= EXPIRE_AFTER_DAYS

    @property
    def unavailable_reason(self) -> str:
        if self.cutoffs is None:
            return "no market-cap cut-offs are stored (see data/reference/amfi_size_bands.json)"
        return (
            f"the stored AMFI list is dated {self.cutoffs.list_date} ({self.age_days} days old, "
            f"limit {EXPIRE_AFTER_DAYS}); AMFI publishes a new list every half year - update "
            "data/reference/amfi_size_bands.json"
        )

    def band_of(self, symbol: str) -> str | None:
        cap = self.market_caps.get(symbol)
        if not self.available or cap is None:
            return None                                # unknown is unclassified, never 'small'
        if cap >= self.cutoffs.large_min_cr:
            return "large"
        if cap >= self.cutoffs.mid_min_cr:
            return "mid"
        return "small"

    def describe(self) -> dict:
        c = self.cutoffs
        if c is None:
            return {"available": False, "reason": self.unavailable_reason}
        warning = None
        if self.age_days > WARN_AFTER_DAYS:
            warning = (f"the AMFI list is {self.age_days} days old; AMFI publishes half-yearly, "
                       "so a newer one is due")
        return {
            "available": self.available,
            "source": c.source, "list_date": c.list_date.isoformat(), "age_days": self.age_days,
            "large_min_cr": c.large_min_cr, "mid_min_cr": c.mid_min_cr,
            "label": f"size bands as of AMFI list dated {c.list_date.isoformat()}",
            "note": ("live market cap compared with AMFI's rank-100 and rank-250 six-month-average "
                     "cut-offs; near a boundary this can differ from AMFI's own category"),
            "warning": warning,
            "reason": None if self.available else self.unavailable_reason,
        }
