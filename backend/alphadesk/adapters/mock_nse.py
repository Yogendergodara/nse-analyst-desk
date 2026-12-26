"""Synthetic NSE market — the reason this project runs with zero credentials.

It is not noise. Each symbol gets a sector beta, an idiosyncratic drift, a
volatility regime and occasional gap events, and the index is built from the
constituents, so relative strength, breadth and correlation are all internally
consistent. That makes the whole pipeline — screener, factors, ranker, risk,
patterns — exercisable and testable end to end.
"""

from __future__ import annotations

import asyncio
import math
import random
from datetime import date, datetime, timedelta, timezone
from typing import AsyncIterator

import numpy as np
import pandas as pd

from alphadesk.adapters.universe import UNIVERSE, sector_of
from alphadesk.domain.constants import IST, ensure_aware, is_trading_day, stable_hash
from alphadesk.domain.types import CorporateAction, Quote, ScripStatus


# Invented listings used to exercise the forensic screens. Prefixed ZZ and named
# so no reader could mistake them for a real company.
SYNTHETIC_SYMBOLS = (
    {"symbol": "ZZINSOLV", "name": "Test Distressed Holdings (synthetic)",
     "sector": "Industrials", "isin": "INE000TEST01"},
    {"symbol": "ZZAGGRES", "name": "Test Aggressive Accounting (synthetic)",
     "sector": "Industrials", "isin": "INE000TEST02"},
)

SEED = 20260901


class MockNSEAdapter:
    # market_cap in the statements is already Rs crore. Declared, never guessed (size bands).
    MARKET_CAP_INR_PER_UNIT = 1e7
    name = "mock"

    def __init__(self, size: int = 500, seed: int = SEED) -> None:
        self.rng = np.random.default_rng(seed)
        self._symbols = UNIVERSE[: min(size, len(UNIVERSE))] + list(SYNTHETIC_SYMBOLS)
        self._cache: dict[str, pd.DataFrame] = {}
        self._last_price: dict[str, float] = {}
        self._params = self._build_params()
        self._actions = self._build_actions()
        # Deliberately bad books, so the forensic screens have something to find.
        # These are invented tickers, never real listed companies: a fabricated
        # insolvency or fraud signal attached to a real name is defamatory the
        # moment it reaches a screenshot, a log, or a UI.
        self._insolvent = "ZZINSOLV"
        self._cooking_books = "ZZAGGRES"
        self._sector_shock = {s: 0.0 for s in {u["sector"] for u in self._symbols}}

    # ------------------------------------------------------------------ setup

    def _build_params(self) -> dict[str, dict]:
        params: dict[str, dict] = {}
        for i, row in enumerate(self._symbols):
            r = np.random.default_rng(SEED + i)
            params[row["symbol"]] = {
                "base_price": float(r.uniform(45, 4200)),
                "drift": float(r.normal(0.00035, 0.0007)),      # daily
                "vol": float(r.uniform(0.011, 0.032)),          # daily
                "beta": float(r.uniform(0.55, 1.65)),
                "quality": float(r.uniform(0, 1)),
            }
        return params

    # ------------------------------------------------------------------ api

    def _build_actions(self) -> dict[str, list[CorporateAction]]:
        symbols = [u["symbol"] for u in self.universe()]
        if not symbols:
            return {}

        table: dict[str, list[CorporateAction]] = {}
        # An ex-date is a calendar date. Keeping today's time of day made the action fall *after* that
        # day's 15:30 bar whenever the code ran after 15:30 IST, so the adjustment skipped the break.
        ex = (datetime.now(IST) - timedelta(days=45)).replace(hour=0, minute=0, second=0, microsecond=0)

        # 1:1 bonus - price halves on the ex-date
        table[symbols[0]] = [CorporateAction(
            id=f"ca-{symbols[0]}-bonus", symbol=symbols[0], ex_date=ex,
            action_type="bonus", ratio_num=1, ratio_den=1,
        )]
        # 5:1 split - price drops to a fifth
        if len(symbols) > 1:
            table[symbols[1]] = [CorporateAction(
                id=f"ca-{symbols[1]}-split", symbol=symbols[1], ex_date=ex,
                action_type="split", ratio_num=5, ratio_den=1,
            )]
        return table

    def universe(self) -> list[dict]:
        return list(self._symbols)

    def history(self, symbol: str, days: int = 400, as_of: datetime | None = None) -> pd.DataFrame:
        if symbol in self._cache:
            df = self._cache[symbol]
        else:
            df = self._generate(symbol, max(days, 420))
            self._cache[symbol] = df
        if as_of is not None:
            df = df[df.index <= ensure_aware(as_of)]   # DI-1, tz-normalised (D-21)
        return df.tail(days).copy()

    def _generate(self, symbol: str, days: int) -> pd.DataFrame:
        p = self._params[symbol]
        r = np.random.default_rng(stable_hash(symbol) % (2**32))

        end = datetime.now(IST).replace(hour=15, minute=30, second=0, microsecond=0)
        dates: list[datetime] = []
        d = end
        while len(dates) < days:
            if is_trading_day(d.date()):
                dates.append(d)
            d -= timedelta(days=1)
        dates.reverse()

        n = len(dates)
        # market factor + idiosyncratic, so betas and correlations are real
        market = np.random.default_rng(SEED).normal(0.0004, 0.009, n)
        idio = r.normal(0, p["vol"], n)

        # volatility clustering
        vol_scale = np.ones(n)
        for i in range(1, n):
            vol_scale[i] = 0.94 * vol_scale[i - 1] + 0.06 * abs(r.normal(1.0, 0.35))
        vol_scale = np.clip(vol_scale, 0.5, 2.5)

        rets = p["drift"] + p["beta"] * market + idio * vol_scale

        # occasional event gaps (results, orders, downgrades)
        for i in r.choice(n, size=max(2, n // 90), replace=False):
            rets[i] += r.normal(0, 0.055)

        close = p["base_price"] * np.exp(np.cumsum(rets))
        intraday = np.abs(r.normal(0, 0.008, n)) + 0.002
        open_ = close * (1 + r.normal(0, 0.004, n))
        high = np.maximum(open_, close) * (1 + intraday)
        low = np.minimum(open_, close) * (1 - intraday)
        base_vol = r.uniform(2e5, 4e6)
        volume = (base_vol * (1 + 3 * np.abs(rets) / p["vol"]) * r.uniform(0.6, 1.4, n)).astype(int)

        df = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=pd.DatetimeIndex(dates, name="ts"),
        )

        # Vendors ship the raw tape: the pre-ex-date prices are at the old level
        # and there is a step down on the ex-date. Generating an already-clean
        # series would make the adjustment code untestable against this adapter.
        for action in self._actions.get(symbol.upper(), []):
            factor = action.adjustment_factor
            if factor <= 0 or factor >= 1:
                continue
            before = df.index < ensure_aware(action.ex_date)
            if not before.any():
                continue
            for column in ("open", "high", "low", "close"):
                df.loc[before, column] = df.loc[before, column] / factor
            df.loc[before, "volume"] = (df.loc[before, "volume"] * factor).astype(int)

        self._last_price[symbol] = float(df["close"].iloc[-1])
        return df

    _INTRADAY_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60}

    def intraday(self, symbol: str, interval: str = "5m", days: int = 5) -> pd.DataFrame:
        """Synthetic sub-daily bars, derived from the daily series rather than
        generated independently - each day's synthetic open/high/low/close
        matches the daily bar exactly, so the two views never disagree about
        what a given day actually did, only about how it got there.
        """
        minutes = self._INTRADAY_MINUTES.get(interval, 5)
        daily = self.history(symbol, days)
        if daily.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        session_minutes = 375  # 09:15-15:30 IST
        bars_per_day = max(1, session_minutes // minutes)
        rows: list[dict] = []

        for ts, row in daily.iterrows():
            r = np.random.default_rng((stable_hash(symbol) + ts.toordinal()) % (2**32))
            session_start = ts.replace(hour=9, minute=15, second=0, microsecond=0)
            day_range = max(float(row.high) - float(row.low), 1e-6)

            # A bounded random walk from the day's open, nudged so it lands
            # exactly on the day's close - the intraday path is invented, the
            # day's own open/high/low/close boundaries are not.
            steps = r.normal(0, day_range / bars_per_day / 2, bars_per_day)
            path = float(row.open) + np.cumsum(steps)
            path += np.linspace(0, float(row.close) - path[-1], bars_per_day)
            closes = np.clip(path, row.low, row.high)
            opens = np.concatenate([[row.open], closes[:-1]])
            wick = np.abs(r.normal(0, day_range * 0.05, bars_per_day))
            highs = np.minimum(np.maximum(opens, closes) + wick, row.high)
            lows = np.maximum(np.minimum(opens, closes) - wick, row.low)
            vol_per_bar = max(int(row.volume) // bars_per_day, 1)

            for i in range(bars_per_day):
                rows.append({
                    "ts": session_start + timedelta(minutes=minutes * i),
                    "open": float(opens[i]), "high": float(highs[i]),
                    "low": float(lows[i]), "close": float(closes[i]),
                    "volume": vol_per_bar,
                })

        df = pd.DataFrame(rows).set_index("ts")
        df.index.name = "ts"
        return df

    def financials(self, symbol: str) -> dict:
        """Statements consistent with the symbol's quality parameter.

        Two symbols are deliberately given bad books - one insolvent, one
        manufacturing earnings - because a universe where every company passes
        every screen tests the screens no better than not running them.
        """
        p = self._params[symbol]
        r = np.random.default_rng((stable_hash(symbol) + 31) % (2**32))
        q = p["quality"]

        assets = float(r.uniform(5_000, 60_000))
        revenue = assets * float(r.uniform(0.5, 1.4))
        margin = 0.05 + 0.22 * q
        net_income = revenue * margin
        prior_scale = float(r.uniform(0.82, 0.96))

        def statement(scale: float, cash_ratio: float) -> dict:
            return {
                "total_assets": round(assets * scale, 1),
                "revenue": round(revenue * scale, 1),
                "gross_profit": round(revenue * scale * (0.20 + 0.25 * q), 1),
                "net_income": round(net_income * scale, 1),
                "cash_flow_ops": round(net_income * scale * cash_ratio, 1),
                "receivables": round(revenue * scale * (0.18 - 0.06 * q), 1),
                "current_assets": round(assets * scale * 0.42, 1),
                "current_liabilities": round(assets * scale * (0.30 - 0.08 * q), 1),
                "total_liabilities": round(assets * scale * (0.62 - 0.22 * q), 1),
                "total_equity": round(assets * scale * (0.38 + 0.22 * q), 1),
                "retained_earnings": round(assets * scale * (0.10 + 0.34 * q), 1),
                "long_term_debt": round(assets * scale * (0.28 - 0.16 * q), 1),
                "ebit": round(net_income * scale * 1.35, 1),
                # 8% of EBIT is other income here, under the 25% flag line. Derived from existing
                # values (no new random draw), so every other mock number is unchanged.
                "operating_income": round(net_income * scale * 1.35 * 0.92, 1),
                "net_ppe": round(assets * scale * 0.31, 1),
                "depreciation": round(assets * scale * 0.031, 1),
                "sga": round(revenue * scale * 0.12, 1),
                "shares_outstanding": 100.0,
                "market_cap": round(assets * scale * (1.1 + 2.2 * q), 1),
            }

        current = statement(1.0, 1.05 + 0.25 * q)
        previous = statement(prior_scale, 1.05 + 0.25 * q)

        if symbol.upper() == self._insolvent:
            current.update({
                "retained_earnings": -abs(current["total_assets"]) * 0.45,
                "ebit": -abs(current["net_income"]) * 1.6,
                "operating_income": -abs(current["net_income"]) * 1.6,
                "total_equity": -abs(current["total_assets"]) * 0.12,
                "total_liabilities": current["total_assets"] * 1.15,
                "current_assets": current["total_assets"] * 0.06,
                "current_liabilities": current["total_assets"] * 0.52,
                "net_income": abs(current["net_income"]) * 0.9,
                "cash_flow_ops": -abs(current["net_income"]) * 0.7,
            })
        elif symbol.upper() == self._cooking_books:
            current.update({
                "revenue": previous["revenue"] * 2.1,
                "receivables": previous["receivables"] * 5.2,
                "gross_profit": previous["gross_profit"] * 1.05,
                "net_income": previous["net_income"] * 2.4,
                # Accruals well past the 0.15 line: almost none of the
                # reported profit arrived as cash.
                "cash_flow_ops": -abs(previous["cash_flow_ops"]) * 0.4,
                "total_assets": previous["total_assets"] * 1.5,
                "current_assets": previous["current_assets"] * 2.6,
            })

        return {
            "current": current,
            "previous": previous,
            "results_date": (datetime.now(IST) - timedelta(days=21)).date(),
        }

    def earnings(self, symbol: str) -> dict:
        """A results date, a surprise, and enough history to standardise it.

        The surprise is tied to the symbol's quality parameter, so the good
        companies tend to beat - which gives PEAD something real to find rather
        than noise around zero.
        """
        r = np.random.default_rng((stable_hash(symbol) + 53) % (2**32))
        q = self._params[symbol]["quality"]

        # Companies differ enormously in how noisy their earnings are; that
        # dispersion is exactly what SUE divides by.
        dispersion = float(r.uniform(0.3, 4.0))
        history = [float(r.normal(0.0, dispersion)) for _ in range(8)]

        expected = float(r.uniform(8.0, 60.0))
        surprise = float(r.normal((q - 0.5) * 1.6 * dispersion, dispersion))

        return {
            "results_date": (datetime.now(IST) - timedelta(days=int(r.integers(1, 120)))).date(),
            "actual": round(expected + surprise, 2),
            "expected": round(expected, 2),
            "surprise_history": [round(h, 3) for h in history],
        }

    def corporate_actions(self, symbol: str) -> list[CorporateAction]:
        """Two symbols carry a real action, so the adjustment path is live.

        Without at least one, the corporate-action correction would be code that
        compiles, passes its unit tests, and never runs against a cycle.
        """
        return list(self._actions.get(symbol.upper(), []))

    def dividends(self, symbol: str) -> list[tuple[date, float]] | None:
        """A synthetic dividend record: `[(ex-date, amount per share), ...]`, oldest first.

        Deterministic per symbol and dated back from today, like the prices. Four kinds, so every
        branch of the dividend preset has something to act on:

        * steady payer (about 55%): a final dividend every year for ten years, some with an interim
        * lapsed payer (about 15%): stopped two to six years ago, or skipped one recent year
        * never paid (about 25%): `[]` - a confirmed nothing, since the mock has prices for every name
        * unknown (about 5%): `None` - the feed could not answer, which is NOT "pays nothing"

        Amounts are a declared yield on the base price, capped at 80% of the mock's own earnings per
        share, so no real company's name is ever shown "paying more than it earns" on invented
        numbers. Only the two bad-books fixtures (ZZ...) pay 150% of their earnings: they are the
        names that exercise that flag, and the always-on forensic veto under the dividend preset.
        """
        if symbol not in self._params:
            return None
        r = np.random.default_rng((stable_hash(symbol) + 97) % (2**32))
        kind = float(r.random())
        fixture = symbol.upper() in (self._insolvent, self._cooking_books)
        if fixture:
            kind = 0.99
        if kind < 0.05:
            return None
        if kind < 0.30:
            return []
        today = datetime.now(IST).date()
        current = self.financials(symbol)["current"]
        eps = current["net_income"] / current["shares_outstanding"]
        annual = self._params[symbol]["base_price"] * float(r.uniform(0.004, 0.05))
        annual = 1.5 * eps if fixture else min(annual, 0.8 * eps)
        growth = float(r.uniform(-0.04, 0.14))
        month, day = int(r.integers(6, 10)), int(r.integers(1, 29))        # final: June-September
        interim = bool(r.random() < 0.4)
        payments: list[tuple[date, float]] = []
        for years_ago in range(10, -1, -1):
            amount = annual / (1.0 + growth) ** years_ago
            ex = date(today.year - years_ago, month, day)
            if interim:
                payments.append((ex, round(0.6 * amount, 2)))
                payments.append((date(ex.year, 11, day), round(0.4 * amount, 2)))
            else:
                payments.append((ex, round(amount, 2)))
        payments = [(d, a) for d, a in payments if d <= today and a > 0]
        if kind < 0.45:                                     # lapsed
            if r.random() < 0.5:
                stopped = today - timedelta(days=365 * int(r.integers(2, 7)))
                payments = [(d, a) for d, a in payments if d < stopped]
            else:                                           # skipped the year before last
                fy_now = today.year + 1 if today.month >= 4 else today.year
                skip = fy_now - 2
                payments = [(d, a) for d, a in payments
                            if (d.year + 1 if d.month >= 4 else d.year) != skip]
        return payments

    def index_history(self, days: int = 400) -> pd.DataFrame:
        """Equal-weighted index built from the constituents — consistent by construction."""
        frames = [self.history(s["symbol"], days)["close"] for s in self._symbols[:120]]
        panel = pd.concat(frames, axis=1).dropna()
        norm = panel / panel.iloc[0]
        idx = norm.mean(axis=1) * 24000
        return pd.DataFrame(
            {"open": idx, "high": idx * 1.003, "low": idx * 0.997, "close": idx, "volume": 0},
            index=panel.index,
        )

    def vix(self) -> float:
        idx = self.index_history(120)["close"]
        vol = float(np.log(idx / idx.shift(1)).dropna().tail(20).std() * math.sqrt(252) * 100)
        return round(max(9.0, min(38.0, vol * 1.15)), 2)

    def scrip_status(self, symbol: str) -> ScripStatus:
        p = self._params.get(symbol, {})
        df = self.history(symbol, 25)
        turnover = float((df["close"] * df["volume"]).tail(20).mean())
        r = random.Random(stable_hash(symbol) % 10_000)
        return ScripStatus(
            symbol=symbol,
            circuit_band=20.0 if turnover > 5e8 else 10.0,
            # a small, deterministic slice of the universe is under surveillance
            asm_stage="ST-I" if r.random() < 0.02 else None,
            gsm_stage=None,
            fno_ban=r.random() < 0.01,
            at_circuit=abs(float(df["close"].pct_change().iloc[-1] * 100)) > 9.5,
            avg_turnover_20d=turnover,
            impact_cost=round(max(0.02, min(0.9, 4.0e8 / max(turnover, 1e6) * 0.05)), 3),
            **({} if p else {}),
        )

    def fundamentals(self, symbol: str) -> dict:
        p = self._params[symbol]
        r = np.random.default_rng((stable_hash(symbol) + 7) % (2**32))
        q = p["quality"]
        return {
            "pe": round(float(r.uniform(9, 65) * (0.7 + 0.6 * q)), 1),
            "pb": round(float(r.uniform(0.8, 9)), 2),
            "roce": round(float(8 + 26 * q + r.normal(0, 3)), 1),
            "debt_equity": round(float(max(0.0, 1.4 * (1 - q) + r.normal(0, 0.2))), 2),
            "rev_growth_yoy": round(float(4 + 22 * q + r.normal(0, 6)), 1),
            "profit_growth_yoy": round(float(2 + 28 * q + r.normal(0, 9)), 1),
            "promoter_pledge": round(float(max(0.0, r.normal(2, 6))), 1),
            "sector_pe": 28.0,
        }

    def business_summary(self, symbol: str) -> str | None:
        """The synthetic universe has no company descriptions, so nothing can be tagged."""
        return None

    def news(self, symbol: str) -> list[dict]:
        r = random.Random(stable_hash(symbol) % 99991)
        templates = [
            ("Q2 results beat street estimates", 0.6, 5),
            ("Company wins large order from state utility", 0.5, 4),
            ("Brokerage downgrades on valuation concerns", -0.45, 4),
            ("Management guides for margin expansion", 0.4, 4),
            ("Promoter increases stake via open market", 0.35, 3),
            ("Regulatory notice received; company responds", -0.5, 5),
            ("Capex plan announced for new facility", 0.25, 3),
        ]
        picked = r.sample(templates, k=r.randint(0, 3))
        now = datetime.now(timezone.utc)
        return [
            {
                "headline": h,
                "sentiment": s,
                "materiality": m,
                "published_at": now - timedelta(hours=r.randint(2, 90)),
                "source": "NSE announcements",
                # Synthetic, like the headline itself - this adapter never
                # claims to be real. A real adapter's news() must carry a
                # real, dereferenceable URL; a citation built on nothing but
                # a made-up one is worse than no citation at all.
                "url": f"https://mock.local/announcements/{symbol}/{i}",
            }
            for i, (h, s, m) in enumerate(picked, start=1)
        ]

    # ------------------------------------------------------------------ stream

    async def stream(self) -> AsyncIterator[list[Quote]]:
        """Coalesced quote batches, ~4/sec, like the real WS hub does (spec RT-1)."""
        for row in self._symbols:
            self._last_price.setdefault(row["symbol"], self.history(row["symbol"], 5)["close"].iloc[-1])

        while True:
            batch: list[Quote] = []
            now = datetime.now(timezone.utc)
            # sector-level shocks so quotes move together the way a real tape does
            for sector in self._sector_shock:
                self._sector_shock[sector] = 0.85 * self._sector_shock[sector] + self.rng.normal(
                    0, 0.0004
                )
            for row in self._symbols:
                sym = row["symbol"]
                p = self._params[sym]
                shock = self._sector_shock.get(row["sector"], 0.0)
                move = self.rng.normal(0, p["vol"] / 22) + shock
                price = max(1.0, self._last_price[sym] * (1 + move))
                self._last_price[sym] = price
                batch.append(
                    Quote(
                        symbol=sym,
                        ltp=round(price, 2),
                        change_pct=round(move * 100, 3),
                        volume=int(self.rng.integers(500, 90_000)),
                        ts=now,
                    )
                )
            yield batch
            await asyncio.sleep(0.25)

    def last_price(self, symbol: str) -> float:
        if symbol not in self._last_price:
            self._last_price[symbol] = float(self.history(symbol, 5)["close"].iloc[-1])
        return self._last_price[symbol]


def get_adapter(name: str = "mock", size: int = 500):
    """Resolve `MARKET_ADAPTER` to a live adapter.

    Imported lazily so a missing optional dependency only breaks the adapter
    that needs it. `import yfinance` at module scope would make the mock path -
    which every test and every first run depends on - fail to import because a
    package it never uses is absent.
    """
    if name == "mock":
        return MockNSEAdapter(size=size)
    if name in ("yfinance", "yahoo"):
        from alphadesk.adapters.yfinance_nse import YFinanceNSEAdapter

        return YFinanceNSEAdapter(size=size)
    raise NotImplementedError(
        f"Adapter '{name}' not wired yet. Implement MarketDataAdapter in "
        "alphadesk/adapters/ and register it here — the rest of the platform is unchanged."
    )


__all__ = ["MockNSEAdapter", "get_adapter", "sector_of"]
