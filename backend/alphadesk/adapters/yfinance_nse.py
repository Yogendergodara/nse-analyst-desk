"""NSE market data from Yahoo Finance.

The first adapter in this project that returns numbers nobody made up.

**What this is honestly good for.** Daily OHLCV going back years, headline
fundamentals, and reported statements — enough to recalibrate every threshold
in `algo/` against real prices instead of a random walk. That is the whole
reason it exists.

**What it is not.** Yahoo is an unofficial, undocumented, scraped source. It
rate-limits, it changes field names without notice, and its Indian coverage is
uneven — PE and market cap are usually present, ROCE and promoter pledge
frequently are not. Yahoo's terms allow personal use; a commercial product
needs a licensed feed. Treat this as a research instrument.

**Three places it cannot answer at all**, each handled by saying so rather than
by filling in a plausible number:

* *Surveillance state.* ASM, GSM and F&O ban are NSE-only data. A `False` here
  would read as "checked, not banned" and silently disarm a hard veto, so
  `ScripStatus.surveillance_known` is set to False and the vetoes that depend
  on it are told to abstain.
* *News sentiment.* Yahoo carries headlines, not scores. Fabricating a
  sentiment number would push an unmeasured value straight into the health
  score, so headlines come back with `sentiment=None` and the scorers skip
  them.
* *Promoter pledge.* Not in the feed. Stays `None`, never `0.0` — the
  difference between "no pledge" and "not disclosed" is the entire signal.

**Splits are already applied.** Yahoo back-adjusts its OHLC for splits and
bonuses. Returning them from `corporate_actions` as well would adjust the
series twice, so only dividends are reported. That is a deliberate divergence
from the mock adapter, which returns raw prices and every action.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, AsyncIterator

import numpy as np
import pandas as pd

from alphadesk.adapters.universe import _CORE, name_of
from alphadesk.algo.news_sentiment import score_headline
from alphadesk.domain.types import CorporateAction, Quote, ScripStatus

log = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

#: Yahoo suffix for NSE. BSE is `.BO`; we never mix the two, because a symbol
#: quoted on both exchanges has two different price series.
NSE_SUFFIX = ".NS"

#: Yahoo rate-limits aggressively and the funnel asks for the same symbol many
#: times in one cycle. Daily bars do not change intraday, so a long TTL is
#: correct rather than merely convenient.
HISTORY_TTL_SECONDS = 3600.0
# Names per batched download. Large enough that a 500-name universe is ~10 requests, small enough
# that one bad ticker or a throttled chunk costs 50 names' worth of fallback, not the universe's.
BATCH_SIZE = 50
INFO_TTL_SECONDS = 6 * 3600.0
QUOTE_TTL_SECONDS = 20.0
#: Intraday bars change every bar close, unlike a daily one - a hint of the
#: interval, not a stale hour, keeps a "today" chart honestly current.
INTRADAY_TTL_SECONDS = 90.0

#: Yahoo's own lookback ceiling per interval (calendar days from today). 1m is
#: capped at 7; the coarser intraday intervals at 60. Requesting past this
#: does not error - it silently returns less than asked for - so the adapter
#: clamps rather than let a UI's "give me 90 days of 5m bars" quietly turn
#: into a shorter, unlabelled series.
_INTRADAY_MAX_DAYS = {
    "1m": 7, "2m": 60, "5m": 60, "15m": 60, "30m": 60, "60m": 60, "90m": 60,
}

#: `stream()` polls; Yahoo has no push feed. Slow enough not to get blocked.
POLL_SECONDS = 20.0

#: Yahoo's row labels for the line items the forensic screens need. Several
#: names per item because the labels differ by company and have changed over
#: time; first match wins.
_BALANCE_SHEET = {
    "total_assets": ["Total Assets"],
    "current_assets": ["Current Assets", "Total Current Assets"],
    "current_liabilities": ["Current Liabilities", "Total Current Liabilities"],
    "total_liabilities": [
        "Total Liabilities Net Minority Interest",
        "Total Liabilities",
    ],
    "total_equity": [
        "Stockholders Equity",
        "Total Equity Gross Minority Interest",
        "Common Stock Equity",
    ],
    "retained_earnings": ["Retained Earnings"],
    "long_term_debt": ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
    "receivables": ["Accounts Receivable", "Receivables", "Net Receivables"],
    "net_ppe": ["Net PPE", "Net Property Plant And Equipment"],
    "shares_outstanding": ["Ordinary Shares Number", "Share Issued"],
}

_INCOME = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "gross_profit": ["Gross Profit"],
    "net_income": ["Net Income", "Net Income Common Stockholders"],
    "ebit": ["EBIT", "Operating Income"],
    # Separate from EBIT, which Yahoo builds from pre-tax profit and so includes other income.
    # Read only to flag that gap (forensics.other_income_flag); never substituted for EBIT.
    "operating_income": ["Operating Income"],
    "sga": [
        "Selling General And Administration",
        "Selling General and Administration",
    ],
}

_CASHFLOW = {
    "cash_flow_ops": [
        "Operating Cash Flow",
        "Cash Flow From Continuing Operating Activities",
    ],
    "depreciation": [
        "Depreciation And Amortization",
        "Depreciation Amortization Depletion",
    ],
}


# ===========================================================================
# the vendor seam
# ===========================================================================


class YahooClient:
    """Every call that touches the network, in one place.

    Isolated so the adapter can be tested without a socket. A test that reaches
    Yahoo is not a test — it fails when the office wifi drops and passes when
    the mapping is wrong but the network is fine.
    """

    def __init__(self) -> None:
        try:
            import yfinance  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - install-time failure
            raise RuntimeError(
                "MARKET_ADAPTER=yfinance needs the yfinance package. "
                "Add it to requirements.txt and rebuild."
            ) from exc
        self._yf = yfinance

    def _ticker(self, yahoo_symbol: str):
        return self._yf.Ticker(yahoo_symbol)

    def history(self, yahoo_symbol: str, days: int) -> pd.DataFrame:
        # `auto_adjust=False` keeps the dividend adjustment out of the OHLC so
        # the platform's own corporate-action path stays in charge of it.
        # Splits are already applied by Yahoo either way.
        return self._ticker(yahoo_symbol).history(
            period=f"{max(days + 15, 30)}d", interval="1d", auto_adjust=False
        )

    def history_batch(self, yahoo_symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
        """One request for many names. A name Yahoo had nothing for is absent from the result
        (an all-NaN column is 'no data', never a frame of NaNs)."""
        raw = self._yf.download(
            list(yahoo_symbols), period=f"{max(days + 15, 30)}d", interval="1d",
            auto_adjust=False, group_by="ticker", threads=True, progress=False,
        )
        out: dict[str, pd.DataFrame] = {}
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            return out
        if not isinstance(raw.columns, pd.MultiIndex):
            # A single ticker comes back flat.
            return {yahoo_symbols[0]: raw} if len(yahoo_symbols) == 1 and raw["Close"].notna().any() else out
        for ticker in raw.columns.get_level_values(0).unique():
            frame = raw[ticker].dropna(how="all")
            if not frame.empty and "Close" in frame.columns and frame["Close"].notna().any():
                out[str(ticker)] = frame
        return out

    def intraday_history(self, yahoo_symbol: str, days: int, interval: str) -> pd.DataFrame:
        return self._ticker(yahoo_symbol).history(
            period=f"{days}d", interval=interval, auto_adjust=False
        )

    def info(self, yahoo_symbol: str) -> dict:
        return dict(self._ticker(yahoo_symbol).info or {})

    def statements(self, yahoo_symbol: str) -> tuple[pd.DataFrame, ...]:
        t = self._ticker(yahoo_symbol)
        return (t.balance_sheet, t.financials, t.cashflow)

    def earnings_dates(self, yahoo_symbol: str) -> pd.DataFrame | None:
        return self._ticker(yahoo_symbol).earnings_dates

    def dividends(self, yahoo_symbol: str) -> pd.Series:
        return self._ticker(yahoo_symbol).dividends

    def news(self, yahoo_symbol: str) -> list[dict]:
        return list(self._ticker(yahoo_symbol).news or [])

    def last_price(self, yahoo_symbol: str) -> float | None:
        fast = self._ticker(yahoo_symbol).fast_info
        for attr in ("last_price", "lastPrice", "regular_market_price"):
            value = getattr(fast, attr, None)
            if isinstance(value, (int, float)) and math.isfinite(value):
                return float(value)
        return None


class _TTLCache:
    """Small, thread-safe, and it stores misses.

    Caching the failures matters more than caching the hits: without it, a
    delisted ticker is re-requested on every stage of every cycle, which is the
    fastest way to get the whole process rate-limited.
    """

    def __init__(self, ttl: float) -> None:
        self._ttl = ttl
        self._data: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[bool, Any]:
        with self._lock:
            entry = self._data.get(key)
        if entry is None:
            return False, None
        stored_at, value = entry
        if time.monotonic() - stored_at > self._ttl:
            return False, None
        return True, value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


# ===========================================================================
# helpers
# ===========================================================================


def _number(value: Any) -> float | None:
    """A float, or `None`. Never a zero standing in for a missing value.

    `0.0` reads downstream as "measured, and found nothing" — a company with no
    debt, a company with no receivables. `None` says the feed did not carry it.
    Collapsing the two turns a data outage into a confident opinion.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _pick(frame: pd.DataFrame | None, labels: list[str], column: int) -> float | None:
    """First matching row label, at the given period column."""
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    if column >= len(frame.columns):
        return None
    for label in labels:
        if label in frame.index:
            return _number(frame.loc[label].iloc[column])
    return None


def _statement(
    balance: pd.DataFrame | None,
    income: pd.DataFrame | None,
    cash: pd.DataFrame | None,
    column: int,
) -> dict:
    out: dict[str, float | None] = {}
    for field, labels in _BALANCE_SHEET.items():
        out[field] = _pick(balance, labels, column)
    for field, labels in _INCOME.items():
        out[field] = _pick(income, labels, column)
    for field, labels in _CASHFLOW.items():
        out[field] = _pick(cash, labels, column)
    return out


def _to_ist_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Yahoo returns tz-aware Asia/Kolkata for NSE, but not always.

    The platform compares these timestamps against `as_of` cutoffs, and naive
    against aware raises. Normalising here keeps that failure out of every
    caller.
    """
    index = pd.to_datetime(frame.index)
    if getattr(index, "tz", None) is None:
        index = index.tz_localize(IST)
    else:
        index = index.tz_convert(IST)
    frame = frame.copy()
    frame.index = index
    return frame


# ===========================================================================
# the adapter
# ===========================================================================


class YFinanceNSEAdapter:
    # Yahoo's marketCap is in rupees. Declared, never guessed (size bands).
    MARKET_CAP_INR_PER_UNIT = 1.0
    # `corporate_actions` returns dividends only (Yahoo already back-adjusts splits and bonuses),
    # and a dividend has a price factor of exactly 1.0, so callers may skip it when adjusting prices.
    CORPORATE_ACTIONS_ADJUST_PRICES = False
    """Real NSE prices and fundamentals, read-only.

    Read-only is structural, not a convention: there is no order method on this
    class and `tests/test_architecture.py` fails if one appears.
    """

    name = "yfinance"

    def __init__(
        self,
        size: int = 500,
        client: YahooClient | None = None,
        symbols: list[dict] | None = None,
    ) -> None:
        self._client = client if client is not None else YahooClient()

        # Only names with a real NSE ticker. The mock pads its universe to 500
        # with generated symbols; asking Yahoo for `NSE347.NS` returns nothing,
        # slowly, 440 times per cycle.
        self._symbols = symbols if symbols is not None else [
            {"symbol": sym, "name": name, "sector": sector, "isin": None}
            for sym, name, sector in _CORE
        ][:size]
        self._by_symbol = {row["symbol"]: row for row in self._symbols}

        self._history_cache = _TTLCache(HISTORY_TTL_SECONDS)
        self._intraday_cache = _TTLCache(INTRADAY_TTL_SECONDS)
        self._info_cache = _TTLCache(INFO_TTL_SECONDS)
        self._statement_cache = _TTLCache(INFO_TTL_SECONDS)
        self._dividend_cache = _TTLCache(INFO_TTL_SECONDS)
        self._quote_cache = _TTLCache(QUOTE_TTL_SECONDS)
        self._last_price: dict[str, float] = {}

        if len(self._symbols) < size:
            log.info(
                "yfinance universe is %d names, not %d: only symbols with a real "
                "NSE ticker are covered",
                len(self._symbols),
                size,
            )

    # ---------------------------------------------------------------- symbols

    def yahoo_symbol(self, symbol: str) -> str:
        return f"{symbol.strip().upper()}{NSE_SUFFIX}"

    def universe(self) -> list[dict]:
        return [dict(row) for row in self._symbols]

    # ---------------------------------------------------------------- prices

    def history(
        self, symbol: str, days: int = 400, as_of: datetime | None = None
    ) -> pd.DataFrame:
        """Daily OHLCV, oldest first, tz-aware, never past `as_of`.

        Returns an *empty* frame rather than raising when Yahoo has nothing.
        One unknown ticker must not take down a 500-name cycle, and the callers
        already treat a short frame as "cannot say".
        """
        frame = self._daily(symbol, days)
        if frame.empty:
            return frame.copy()
        if as_of is not None:
            cutoff = as_of if as_of.tzinfo else as_of.replace(tzinfo=IST)
            frame = frame[frame.index <= cutoff]
        return frame.tail(days).copy()

    def _daily(self, symbol: str, days: int) -> pd.DataFrame:
        """The symbol's daily frame covering at least `days` bars, fetched at most once per TTL.

        One entry per symbol holding the longest window fetched so far: a shorter request is a slice
        of it (5, 25, 180 and 400 bars of one stock used to be four Yahoo requests), a longer one
        replaces it. A name Yahoo had nothing for is remembered as empty for the same reason.
        """
        hit, entry = self._history_cache.get(symbol)
        if hit and entry[0] >= days:
            return entry[1]
        frame = self._fetch_history(symbol, days)
        self._history_cache.put(symbol, (days, frame))
        return frame

    def prefetch_history(self, symbols: list[str], days: int) -> None:
        """Warm the history cache with batched downloads (a 500-name universe is ~10 requests, not
        500). Best effort: a chunk that fails, and any name a chunk did not return, is left uncached,
        so `history()` fetches it singly exactly as before. Nothing is fabricated for a lost name."""
        batch = getattr(self._client, "history_batch", None)
        if batch is None:
            return
        todo = []
        for symbol in symbols:
            hit, entry = self._history_cache.get(symbol)
            if not (hit and entry[0] >= days):
                todo.append(symbol)
        for start in range(0, len(todo), BATCH_SIZE):
            chunk = todo[start:start + BATCH_SIZE]
            try:
                frames = batch([self.yahoo_symbol(s) for s in chunk], days)
            except Exception as exc:
                log.warning("batched history failed for %d names (%s): falling back to single", len(chunk), exc)
                continue
            for symbol in chunk:
                raw = frames.get(self.yahoo_symbol(symbol))
                if raw is None:
                    continue
                parsed = self._parse_history(symbol, lambda raw=raw: raw)
                if not parsed.empty:
                    self._history_cache.put(symbol, (days, parsed))

    def intraday(self, symbol: str, interval: str = "5m", days: int = 5) -> pd.DataFrame:
        """Sub-daily OHLCV — the "is this actually live" view a daily chart
        cannot give: a daily bar only ever plots once that trading day fully
        closes, so today's session shows nothing on it until after close.

        Clamped to Yahoo's own lookback ceiling per interval, and to a short
        TTL rather than the daily bar's hour-long one, since the whole point is
        that this changes within the day.
        """
        max_days = _INTRADAY_MAX_DAYS.get(interval, 5)
        days = min(days, max_days)
        key = f"{symbol}:{interval}:{days}"
        hit, cached = self._intraday_cache.get(key)
        if not hit:
            cached = self._fetch_intraday(symbol, interval, days)
            self._intraday_cache.put(key, cached)
        return cached.copy()

    def _fetch_intraday(self, symbol: str, interval: str, days: int) -> pd.DataFrame:
        return self._parse_history(
            symbol,
            lambda: self._client.intraday_history(self.yahoo_symbol(symbol), days, interval),
        )

    def _fetch_history(self, symbol: str, days: int) -> pd.DataFrame:
        return self._parse_history(
            symbol, lambda: self._client.history(self.yahoo_symbol(symbol), days)
        )

    def _parse_history(self, symbol: str, fetch) -> pd.DataFrame:
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        try:
            raw = fetch()
        except Exception as exc:
            log.warning("yfinance history failed for %s: %s", symbol, exc)
            return empty
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            log.info("yfinance returned no history for %s", symbol)
            return empty

        frame = _to_ist_index(raw)
        frame = frame.rename(columns={c: str(c).lower().replace(" ", "_") for c in frame.columns})
        wanted = ["open", "high", "low", "close", "volume"]
        if any(c not in frame.columns for c in wanted):
            log.warning("yfinance history for %s is missing OHLCV columns", symbol)
            return empty

        frame = frame[wanted].astype(float)
        # A zero or negative price is a feed error, not a cheap stock. Left in,
        # it produces NaN log-returns and a fabricated Hurst exponent.
        frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
        return frame.sort_index().dropna(subset=["close"])

    def last_price(self, symbol: str) -> float:
        hit, cached = self._quote_cache.get(symbol)
        if hit:
            return cached

        price: float | None = None
        try:
            price = self._client.last_price(self.yahoo_symbol(symbol))
        except Exception as exc:
            log.debug("yfinance quote failed for %s: %s", symbol, exc)

        if price is None:
            frame = self.history(symbol, 5)
            if not frame.empty:
                price = float(frame["close"].iloc[-1])

        if price is None:
            # Nothing to fall back on. The caller must not receive a made-up
            # price, so the last known one is reused and only a genuine cold
            # miss raises.
            if symbol in self._last_price:
                return self._last_price[symbol]
            raise KeyError(f"no price available for {symbol}")

        self._quote_cache.put(symbol, price)
        self._last_price[symbol] = price
        return price

    def index_history(self, days: int = 400) -> pd.DataFrame:
        """NIFTY 50, the real one.

        The mock builds an equal-weighted index from its own constituents, which
        is self-consistent by construction. Here the benchmark is genuinely
        exogenous, which is the point — beta and relative strength measured
        against an index you built from the same series are not measurements.
        """
        key = f"__index__:{days}"
        hit, cached = self._history_cache.get(key)
        if hit:
            return cached.tail(days).copy()

        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        try:
            raw = self._client.history("^NSEI", days)
        except Exception as exc:
            log.warning("yfinance index history failed: %s", exc)
            self._history_cache.put(key, empty)
            return empty.copy()

        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            self._history_cache.put(key, empty)
            return empty.copy()

        frame = _to_ist_index(raw)
        frame = frame.rename(columns={c: str(c).lower().replace(" ", "_") for c in frame.columns})
        wanted = [c for c in ["open", "high", "low", "close", "volume"] if c in frame.columns]
        frame = frame[wanted].astype(float).sort_index()
        self._history_cache.put(key, frame)
        return frame.tail(days).copy()

    def vix(self) -> float:
        """Realised volatility of NIFTY, not India VIX.

        India VIX is an *implied* number and Yahoo does not carry it. Realised
        is a different quantity that happens to live on the same scale, so it
        is named for what it is everywhere it surfaces.
        """
        index = self.index_history(120)
        if index.empty or len(index) < 25:
            return float("nan")
        closes = index["close"]
        returns = np.log(closes / closes.shift(1)).dropna().tail(20)
        if returns.empty:
            return float("nan")
        return round(float(returns.std() * math.sqrt(252) * 100), 2)

    # ----------------------------------------------------------- fundamentals

    def _info(self, symbol: str) -> dict:
        hit, cached = self._info_cache.get(symbol)
        if hit:
            return cached
        try:
            info = self._client.info(self.yahoo_symbol(symbol))
        except Exception as exc:
            log.info("yfinance info failed for %s: %s", symbol, exc)
            info = {}
        self._info_cache.put(symbol, info)
        return info

    def fundamentals(self, symbol: str) -> dict:
        """The ratio sheet the screener and themed queries read.

        Every value is `float | None`. Yahoo's Indian coverage is uneven and a
        missing ratio must stay missing: a `0.0` debt-to-equity would rank a
        company with undisclosed borrowings as the safest name in the universe.
        """
        info = self._info(symbol)

        debt_equity = _number(info.get("debtToEquity"))
        if debt_equity is not None:
            # Yahoo reports this as a percentage; the rest of the platform uses
            # a ratio, and 143.0 against a 1.5 threshold vetoes everything.
            debt_equity = round(debt_equity / 100.0, 3)

        return {
            "pe": _round(_number(info.get("trailingPE")), 2),
            "pb": _round(_number(info.get("priceToBook")), 2),
            # Yahoo has no ROCE. ROE is the closest published figure and it is
            # a different ratio - it ignores debt entirely - so it is reported
            # under its own name and `roce` stays None rather than borrowing it.
            "roce": None,
            "roe": _as_percent(info.get("returnOnEquity")),
            "debt_equity": debt_equity,
            "rev_growth_yoy": _as_percent(info.get("revenueGrowth")),
            "profit_growth_yoy": _as_percent(info.get("earningsGrowth")),
            # Not in the feed at all. `None`, never 0.0 - the difference
            # between "no pledge" and "not disclosed" is the whole signal.
            "promoter_pledge": None,
            "sector_pe": None,
            "market_cap": _number(info.get("marketCap")),
            "return_6m": self._trailing_return(symbol, 126),
        }

    def listing_date(self, symbol: str) -> date | None:
        """The first day Yahoo has a price for this company (its first NSE trading day for a
        recent IPO; the start of Yahoo's data - 1996 - for an old one). None when Yahoo has none,
        e.g. a renamed ticker. Good for 'listed within N years', not an official listing date."""
        info = self._info(symbol)
        epoch = info.get("firstTradeDateEpochUtc") or info.get("firstTradeDateMilliseconds")
        if epoch is None:
            return None
        try:
            seconds = epoch / 1000.0 if epoch > 1e11 else float(epoch)
            return datetime.fromtimestamp(seconds, tz=timezone.utc).date()
        except (TypeError, ValueError, OverflowError, OSError):
            return None

    def dividends(self, symbol: str) -> list[tuple[date, float]] | None:
        """Every dividend Yahoo lists: `[(ex-date in IST, amount per share), ...]`, oldest first.

        The SERIES only (`Ticker.dividends`). Yahoo's summary fields (`trailingAnnualDividendRate`
        and friends) are wrong for NSE names - 0.0 for ITC, ONGC, POWERGRID (TRACKER H10) - and are
        never read. `None` when Yahoo could not be asked or gave nothing readable. `[]` when it
        answered with an empty series, which is "pays nothing" only for a symbol that also has
        prices: a renamed ticker returns no dividends and no prices. That call is the caller's
        (`algo/dividend.record`), because only the caller knows whether prices exist.
        """
        hit, cached = self._dividend_cache.get(symbol)
        if hit:
            return None if cached is None else list(cached)
        try:
            series = self._client.dividends(self.yahoo_symbol(symbol))
        except Exception as exc:
            log.info("yfinance dividends failed for %s: %s", symbol, exc)
            self._dividend_cache.put(symbol, None)
            return None
        out: list[tuple[date, float]] | None = None
        if series is not None:
            out = []
            for stamp, amount in series.items():
                value = _number(amount)
                if value is None or value <= 0:
                    continue
                ts = pd.Timestamp(stamp)
                ts = ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)
                out.append((ts.date(), value))
            if len(series) and not out:          # entries, none of them readable: unknown
                out = None
            elif out:
                out.sort()
        self._dividend_cache.put(symbol, out)
        return None if out is None else list(out)

    def _trailing_return(self, symbol: str, bars: int) -> float | None:
        frame = self.history(symbol, bars + 10)
        if len(frame) < bars // 2:
            return None
        closes = frame["close"]
        first, last = float(closes.iloc[0]), float(closes.iloc[-1])
        if first <= 0:
            return None
        return round((last / first - 1) * 100, 2)

    def financials(self, symbol: str) -> dict:
        """Reported statements, current and previous period.

        `{}` when Yahoo has nothing, which the forensic screens read as "no
        view" — never as "clean". A Beneish M-score computed from zeros is a
        fraud accusation manufactured out of a missing file.
        """
        hit, cached = self._statement_cache.get(symbol)
        if hit:
            return cached

        try:
            balance, income, cash = self._client.statements(self.yahoo_symbol(symbol))
        except Exception as exc:
            log.info("yfinance statements failed for %s: %s", symbol, exc)
            self._statement_cache.put(symbol, {})
            return {}

        frames = [f for f in (balance, income, cash) if isinstance(f, pd.DataFrame)]
        if not frames or all(f.empty for f in frames):
            self._statement_cache.put(symbol, {})
            return {}

        current = _statement(balance, income, cash, 0)
        previous = _statement(balance, income, cash, 1)

        if all(v is None for v in current.values()):
            self._statement_cache.put(symbol, {})
            return {}

        market_cap = _number(self._info(symbol).get("marketCap"))
        current["market_cap"] = market_cap
        previous["market_cap"] = None  # no historical cap in the feed

        columns = getattr(balance, "columns", [])
        results_date: date | None = None
        if len(columns):
            try:
                results_date = pd.Timestamp(columns[0]).date()
            except (TypeError, ValueError):
                results_date = None

        out = {"current": current, "previous": previous, "results_date": results_date}
        # The year before `previous`, where Yahoo has it: a CHANGE in the Piotroski F-score needs
        # three years (H17). Absent rather than a dict of Nones when the column is not there.
        earlier = _statement(balance, income, cash, 2)
        if any(v is not None for v in earlier.values()):
            earlier["market_cap"] = None
            out["earlier"] = earlier
        self._statement_cache.put(symbol, out)
        return out

    def earnings(self, symbol: str) -> dict:
        """Reported vs estimated EPS, plus the history that makes it readable.

        A surprise without its own history is uninterpretable — a two-rupee beat
        means nothing until you know whether this company usually beats by ten
        paise or by twenty rupees. With fewer than four past quarters there is
        no dispersion to divide by, so `{}` is returned and SUE abstains.
        """
        try:
            table = self._client.earnings_dates(self.yahoo_symbol(symbol))
        except Exception as exc:
            log.info("yfinance earnings failed for %s: %s", symbol, exc)
            return {}

        if not isinstance(table, pd.DataFrame) or table.empty:
            return {}

        reported = _column(table, ["Reported EPS", "reportedEPS"])
        estimate = _column(table, ["EPS Estimate", "epsEstimate"])
        if reported is None or estimate is None:
            return {}

        rows = pd.DataFrame({"actual": reported, "expected": estimate}).dropna()
        if rows.empty:
            return {}

        # Newest first is Yahoo's order; make it explicit rather than assumed.
        rows = rows.sort_index(ascending=False)
        latest = rows.iloc[0]
        history = [
            round(float(a - e), 3)
            for a, e in zip(rows["actual"].iloc[1:9], rows["expected"].iloc[1:9])
        ]
        if len(history) < 4:
            return {}

        try:
            results_date = pd.Timestamp(rows.index[0]).date()
        except (TypeError, ValueError):
            results_date = None

        return {
            "results_date": results_date,
            "actual": round(float(latest["actual"]), 2),
            "expected": round(float(latest["expected"]), 2),
            "surprise_history": history,
        }

    # ------------------------------------------------------- corporate actions

    def corporate_actions(self, symbol: str) -> list[CorporateAction]:
        """Dividends only, and that is deliberate.

        Yahoo has already back-adjusted its OHLC for splits and bonuses.
        Reporting them here as well would apply the adjustment a second time and
        turn a clean series into a broken one — the exact failure the corporate
        action path exists to prevent, caused by the fix for it.
        """
        try:
            dividends = self._client.dividends(self.yahoo_symbol(symbol))
        except Exception as exc:
            log.info("yfinance dividends failed for %s: %s", symbol, exc)
            return []

        if dividends is None or len(dividends) == 0:
            return []

        actions: list[CorporateAction] = []
        for stamp, amount in dividends.items():
            value = _number(amount)
            if value is None or value <= 0:
                continue
            ex_date = pd.Timestamp(stamp)
            if ex_date.tzinfo is None:
                ex_date = ex_date.tz_localize(IST)
            actions.append(
                CorporateAction(
                    id=f"{symbol}-div-{ex_date.date()}",
                    symbol=symbol.upper(),
                    ex_date=ex_date.to_pydatetime(),
                    action_type="dividend",
                    amount=value,
                )
            )
        return actions

    # ------------------------------------------------------------ surveillance

    def scrip_status(self, symbol: str) -> ScripStatus:
        """Liquidity is measurable here. Surveillance state is not.

        ASM, GSM and F&O ban come from NSE circulars and exist nowhere in this
        feed. Returning `fno_ban=False` would be a lie a hard veto acts on, so
        `surveillance_known=False` is set and the veto abstains instead of
        clearing the name.
        """
        frame = self.history(symbol, 25)
        turnover = 0.0
        at_circuit = False
        if not frame.empty:
            turnover = float((frame["close"] * frame["volume"]).tail(20).mean())
            moves = frame["close"].pct_change().dropna()
            if not moves.empty:
                at_circuit = abs(float(moves.iloc[-1]) * 100) > 9.5

        return ScripStatus(
            symbol=symbol.upper(),
            circuit_band=20.0 if turnover > 5e8 else 10.0,
            asm_stage=None,
            gsm_stage=None,
            fno_ban=False,
            at_circuit=at_circuit,
            avg_turnover_20d=turnover,
            surveillance_known=False,
        )

    # ------------------------------------------------------------------- news

    def business_summary(self, symbol: str) -> str | None:
        """The company's own description of its business, for industry tagging.

        None when Yahoo has none - never a placeholder string a tagger could quote.
        """
        text = self._info(symbol).get("longBusinessSummary")
        return text.strip() if isinstance(text, str) and text.strip() else None

    def news(self, symbol: str) -> list[dict]:
        """Real headlines, verified to be about this company.

        Two separate refusals here, and both still matter.

        *No invented sentiment.* Yahoo carries the article, not a score.
        `algo/news_sentiment.py` scores each headline against a fixed financial
        phrase lexicon — real arithmetic over the real text, not a fabricated
        number — and a headline matching nothing in the lexicon keeps
        `sentiment=None`/`materiality=None` rather than being called neutral.
        It is a materially weaker signal than a real NLP model (ALGORITHMS.md
        P2 #21, still open): no context, no negation handling.

        *No unverified attribution.* Yahoo's news for an NSE ticker is not
        reliably about that company. Asked for `TCS.NS` it returned articles
        about an unrelated US firm, with `relatedTickers` set to null — so
        there is no field that separates the good items from the bad. Attaching
        another company's results, or its distress, to a real name is
        defamatory the moment it reaches a screenshot, and nothing downstream
        re-checks it. Every item must therefore name the company to survive.

        This drops real articles that refer to a company only obliquely. That
        is the safe direction to be wrong in.
        """
        try:
            raw = self._client.news(self.yahoo_symbol(symbol))
        except Exception as exc:
            log.info("yfinance news failed for %s: %s", symbol, exc)
            return []

        tokens = _identity_tokens(symbol, name_of(symbol))
        items: list[dict] = []
        discarded = 0
        for entry in raw or []:
            content = entry.get("content") if isinstance(entry, dict) else None
            source = content if isinstance(content, dict) else entry
            if not isinstance(source, dict):
                continue
            headline = source.get("title") or source.get("headline")
            if not headline:
                continue

            haystack = " ".join(
                str(source.get(field) or "")
                for field in ("title", "headline", "summary", "description")
            )
            if not _mentions(haystack, tokens):
                discarded += 1
                continue

            sentiment, materiality = score_headline(haystack)
            items.append(
                {
                    "headline": str(headline),
                    "sentiment": sentiment,
                    "materiality": materiality,
                    "published_at": _published_at(source),
                    "source": str(
                        (source.get("provider") or {}).get("displayName")
                        if isinstance(source.get("provider"), dict)
                        else source.get("publisher") or "Yahoo Finance"
                    ),
                    "url": source.get("canonicalUrl", {}).get("url")
                    if isinstance(source.get("canonicalUrl"), dict)
                    else source.get("link"),
                }
            )

        if discarded:
            log.info(
                "dropped %d of %d Yahoo headlines for %s: they do not name the "
                "company",
                discarded,
                len(raw or []),
                symbol,
            )
        return items

    # ----------------------------------------------------------------- stream

    async def stream(self) -> AsyncIterator[list[Quote]]:
        """Polled, not pushed. Yahoo has no tick feed.

        Named a stream because the platform consumes one, but every consumer
        should know these are ~20-second snapshots: a stop-loss evaluated on
        this cannot claim intraday precision.

        Every symbol's price used to be fetched one at a time, synchronously,
        on the event loop thread - each a real network round-trip. For a
        universe of hundreds of names that serialised into a sweep lasting
        far longer than `POLL_SECONDS` itself, and for the whole of it the
        entire process was frozen: no other request served, no WebSocket
        frame sent, live quotes arriving so rarely a chart fed by them looked
        static. Concurrent and off-thread now, capped so this does not turn
        into hundreds of simultaneous requests hammering Yahoo at once.
        """
        previous: dict[str, float] = {}
        semaphore = asyncio.Semaphore(10)

        async def _price_one(sym: str) -> tuple[str, float | None]:
            async with semaphore:
                try:
                    return sym, await asyncio.to_thread(self.last_price, sym)
                except KeyError:
                    return sym, None

        while True:
            now = datetime.now(timezone.utc)
            results = await asyncio.gather(
                *[_price_one(row["symbol"]) for row in self._symbols]
            )

            batch: list[Quote] = []
            for sym, price in results:
                if price is None:
                    continue
                last = previous.get(sym)
                change = ((price / last - 1) * 100) if last else 0.0
                previous[sym] = price
                batch.append(
                    Quote(
                        symbol=sym,
                        ltp=round(price, 2),
                        change_pct=round(change, 3),
                        # Yahoo's fast quote has no per-tick volume. Zero here
                        # is the true count of shares seen by this adapter, not
                        # a claim about the tape.
                        volume=0,
                        ts=now,
                    )
                )
            if batch:
                yield batch
            await asyncio.sleep(POLL_SECONDS)


# ===========================================================================
# small helpers used above
# ===========================================================================


#: Words that identify no company on their own. "Bank" would match every
#: banking headline ever written to every bank in the universe.
_GENERIC_NAME_WORDS = {
    "limited", "ltd", "india", "indian", "industries", "industry", "company",
    "corporation", "corp", "enterprises", "holdings", "group", "bank",
    "finance", "financial", "services", "service", "motors", "motor", "steel",
    "power", "energy", "chemicals", "chemical", "pharma", "pharmaceuticals",
    "technologies", "technology", "tech", "consumer", "products", "national",
    "international", "and", "the", "of",
}


def _identity_tokens(symbol: str, name: str | None) -> set[str]:
    """What a headline must mention to count as being about this company."""
    tokens = {symbol.strip().lower()}
    for word in re.split(r"[^A-Za-z0-9]+", (name or "")):
        lowered = word.lower()
        if len(lowered) >= 4 and lowered not in _GENERIC_NAME_WORDS:
            tokens.add(lowered)
    return {t for t in tokens if t}


def _mentions(text: str, tokens: set[str]) -> bool:
    """Whole-word match. Without the boundary, `TCS` matches inside `BTCS`."""
    lowered = text.lower()
    return any(re.search(r"\b" + re.escape(token) + r"\b", lowered) for token in tokens)


def _round(value: float | None, places: int) -> float | None:
    return None if value is None else round(value, places)


def _as_percent(value: Any) -> float | None:
    """Yahoo returns growth and return ratios as fractions; the platform uses
    percentages. 0.184 and 18.4 against an 18% threshold are opposite answers."""
    number = _number(value)
    return None if number is None else round(number * 100, 2)


def _column(frame: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return None


def _published_at(entry: dict) -> datetime:
    for key in ("pubDate", "displayTime", "providerPublishTime"):
        value = entry.get(key)
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        if isinstance(value, str):
            try:
                stamp = pd.Timestamp(value)
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize(timezone.utc)
                return stamp.to_pydatetime()
            except (TypeError, ValueError):
                continue
    return datetime.now(timezone.utc)


__all__ = ["YFinanceNSEAdapter", "YahooClient"]
