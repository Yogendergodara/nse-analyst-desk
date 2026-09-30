"""Market data adapter interface.

Every vendor sits behind this. The mock adapter implements it fully so the whole
platform runs with no credentials; Kite/Upstox implement the same three methods.
Read-only by design — there is no order method here, and there never will be
(spec D2 / NFR-506).
"""

from __future__ import annotations

from datetime import datetime
from typing import AsyncIterator, Protocol

import pandas as pd

from alphadesk.domain.types import CorporateAction, Quote, ScripStatus


class MarketDataAdapter(Protocol):
    name: str

    def universe(self) -> list[dict]:
        """[{symbol, name, sector, isin}, ...]"""
        ...

    def history(self, symbol: str, days: int, as_of: datetime | None = None) -> pd.DataFrame:
        """OHLCV indexed by timestamp, strictly <= as_of (spec DI-1)."""
        ...

    def intraday(self, symbol: str, interval: str = "5m", days: int = 5) -> pd.DataFrame:
        """Sub-daily OHLCV, for the one thing a daily bar structurally cannot
        show: today's session before it closes. Implemented by mock and
        yfinance; a vendor that cannot supply it should simply not define this
        method rather than return an empty frame that reads as "no trading
        today" - callers should treat a missing attribute as "not offered by
        this adapter," same as any other optional capability.
        """
        ...

    def scrip_status(self, symbol: str) -> ScripStatus:
        ...

    def financials(self, symbol: str) -> dict:
        """Full statements, as `{"current": {...}, "previous": {...}}`, plus `"earlier"` (the year
        before `previous`) where the vendor has a third annual period.

        Distinct from the ratio summary: the forensic screens need line items -
        receivables, accruals, retained earnings - and a ratio sheet cannot
        reconstruct them. `{}` where the vendor supplies nothing, which the
        screens read as "no view", never as "clean".
        """
        ...

    def earnings(self, symbol: str) -> dict:
        """Reported vs expected EPS, and the history of past surprises.

        `{"results_date": date, "actual": float, "expected": float,
          "surprise_history": [float, ...]}`

        The history is what makes a surprise interpretable: a Rs 2 beat means
        nothing until you know whether this company usually beats by Rs 0.1 or
        by Rs 20. Without it, PEAD has a date and no magnitude.
        """
        ...

    def corporate_actions(self, symbol: str) -> list[CorporateAction]:
        """Actions on record, so the price series can be back-adjusted.

        Part of the contract rather than an optional extra: a vendor that cannot
        supply these supplies a price history with unannounced 50% drops in it,
        and every indicator computed on that history is wrong.
        """
        ...

    def stream(self) -> AsyncIterator[list[Quote]]:
        ...
