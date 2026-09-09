"""Portfolio-level risk: the null case (GAPS §9.4).

`PortfolioService.risk()` used to fall back to `var_95=cvar_95=max_drawdown=0.0,
beta=1.0` whenever there was not enough overlapping return history (20+ days)
across the book. Zero reads as "measured, and riskless" - exactly backwards for
a book that could not be measured at all, and the one case CLAUDE.md's own rule
("None is not 0.0") exists to catch. A thin-history portfolio showed up as the
single safest book on the desk, with no warning anywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphadesk.data.store import MemoryStore
from alphadesk.domain.types import PositionHealth, Verdict
from alphadesk.services.portfolio import PortfolioService


def _health(symbol: str, qty: float = 10, price: float = 100.0) -> PositionHealth:
    return PositionHealth(
        position_id=f"p-{symbol}", symbol=symbol, ltp=price, qty=qty, avg_price=price,
        invested=qty * price, current_value=qty * price, pnl_abs=0.0, pnl_pct=0.0,
        net_pnl_after_costs=0.0, health_score=50.0, verdict=Verdict.HOLD,
        reason="", drivers={}, days_held=1,
    )


class _ShortHistoryAdapter:
    """Ten bars - real prices, nowhere near the 20+ overlapping days
    `historical_var` requires."""

    def history(self, symbol: str, days: int, as_of=None) -> pd.DataFrame:
        idx = pd.date_range("2026-08-01", periods=10, freq="D")
        prices = 100 + np.arange(10, dtype=float)
        return pd.DataFrame({"close": prices}, index=idx)


class _LongHistoryAdapter:
    """300 bars of real (noisy, not flat) returns - enough to compute a real
    number, so the positive case is checked too, not just the null one."""

    def history(self, symbol: str, days: int, as_of=None) -> pd.DataFrame:
        rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
        idx = pd.date_range("2025-01-01", periods=300, freq="D")
        prices = 100 * np.cumprod(1 + rng.normal(0.0002, 0.015, 300))
        return pd.DataFrame({"close": prices}, index=idx)

    def index_history(self, days: int) -> pd.DataFrame:
        rng = np.random.default_rng(99)
        idx = pd.date_range("2025-01-01", periods=300, freq="D")
        prices = 100 * np.cumprod(1 + rng.normal(0.0002, 0.012, 300))
        return pd.DataFrame({"close": prices}, index=idx)


@pytest.fixture
def svc() -> PortfolioService:
    return PortfolioService(MemoryStore())


async def test_insufficient_history_reports_none_not_zero(svc):
    """The headline failure: a thin-history book must say it could not be
    measured, not report itself as the safest portfolio on the desk."""
    risk = await svc.risk(_ShortHistoryAdapter(), [_health("TCS"), _health("INFY")])

    assert risk.var_95 is None
    assert risk.cvar_95 is None
    assert risk.beta is None
    assert risk.max_drawdown is None
    assert any("cannot be computed" in w for w in risk.warnings)


async def test_sufficient_history_computes_real_numbers(svc):
    """The other half of the same bug: the fix must not turn a computable
    book into a permanent None either."""
    risk = await svc.risk(_LongHistoryAdapter(), [_health("TCS"), _health("INFY")])

    assert risk.var_95 is not None and risk.var_95 >= 0
    assert risk.cvar_95 is not None and risk.cvar_95 >= risk.var_95
    assert risk.beta is not None
    assert risk.max_drawdown is not None and risk.max_drawdown <= 0


async def test_an_empty_portfolio_is_a_true_zero_not_a_missing_measurement(svc):
    """Contrast case: no positions at all is genuinely riskless, not unknown -
    the fix must not blur that distinction either."""
    risk = await svc.risk(_ShortHistoryAdapter(), [])

    assert risk.var_95 == 0
    assert risk.warnings == []


class _DeepDrawdownAdapter:
    """300 bars: a steady climb, then a hard, sustained fall - a deterministic
    drawdown past the watch threshold, not left to chance the way random
    noise would be."""

    def history(self, symbol: str, days: int, as_of=None) -> pd.DataFrame:
        idx = pd.date_range("2025-01-01", periods=300, freq="D")
        up = 100 * np.cumprod(np.full(150, 1.01))
        down = up[-1] * np.cumprod(np.full(150, 0.996))  # ~45% off the peak
        return pd.DataFrame({"close": np.concatenate([up, down])}, index=idx)

    def index_history(self, days: int) -> pd.DataFrame:
        idx = pd.date_range("2025-01-01", periods=300, freq="D")
        rng = np.random.default_rng(1)
        prices = 100 * np.cumprod(1 + rng.normal(0.0002, 0.012, 300))
        return pd.DataFrame({"close": prices}, index=idx)


async def test_a_deep_drawdown_is_warned_about_not_auto_halted(svc):
    """§9.4: a number for a human to act on. The kill switch stays manual
    (api/app.py::engage_kill_switch) - this only ever appends a warning."""
    from alphadesk.config import settings

    risk = await svc.risk(_DeepDrawdownAdapter(), [_health("TCS"), _health("INFY")])

    assert risk.max_drawdown is not None
    assert abs(risk.max_drawdown) > settings.max_drawdown_warning_pct
    assert any("above the" in w and "watch threshold" in w for w in risk.warnings)
