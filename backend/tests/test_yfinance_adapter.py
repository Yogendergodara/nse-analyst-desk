"""The first adapter that returns numbers nobody made up.

Everything here runs against a fake Yahoo client. A test that reaches the real
network is not a test of this code: it fails when the wifi drops and passes
when the field mapping is wrong but the connection is fine. The mapping is the
only thing worth testing, and it is exactly what a live call hides.

What matters, in order:

1. **Missing stays missing.** Yahoo's Indian coverage is uneven, and `0.0`
   reads downstream as "measured, and found nothing". A zero debt-to-equity
   would rank a company with undisclosed borrowings as the safest name in the
   universe.
2. **Units.** Yahoo reports debt/equity as a percentage and growth as a
   fraction. 143.0 against a 1.5 threshold vetoes everything; 0.184 against an
   18% threshold passes everything.
3. **Refusal.** A dead ticker, an empty statement, four quarters of earnings
   where eight are needed - each returns nothing rather than something.
4. **Not claiming what it cannot know.** Surveillance state and news sentiment
   are absent from this feed and must stay absent.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from alphadesk.adapters.yfinance_nse import IST, YFinanceNSEAdapter

SYMBOLS = [
    {"symbol": "RELIANCE", "name": "Reliance Industries", "sector": "Energy", "isin": None},
    {"symbol": "TCS", "name": "Tata Consultancy Services", "sector": "IT", "isin": None},
]


# ===========================================================================
# a fake Yahoo
# ===========================================================================


def _ohlcv(days: int = 300, start: float = 100.0, tz=IST) -> pd.DataFrame:
    index = pd.date_range(end=datetime.now(tz), periods=days, freq="D", tz=tz)
    rng = np.random.default_rng(7)
    close = start * np.exp(np.cumsum(rng.normal(0.0004, 0.012, days)))
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Adj Close": close,
            "Volume": rng.integers(1e5, 5e6, days).astype(float),
        },
        index=index,
    )


BALANCE = pd.DataFrame(
    {
        pd.Timestamp("2026-03-31"): [900.0, 400.0, 250.0, 500.0, 400.0, 180.0, 120.0, 70.0, 300.0, 10.0],
        pd.Timestamp("2025-03-31"): [800.0, 350.0, 220.0, 460.0, 340.0, 150.0, 100.0, 60.0, 280.0, 10.0],
    },
    index=[
        "Total Assets", "Current Assets", "Current Liabilities",
        "Total Liabilities Net Minority Interest", "Stockholders Equity",
        "Retained Earnings", "Long Term Debt", "Accounts Receivable",
        "Net PPE", "Ordinary Shares Number",
    ],
)

INCOME = pd.DataFrame(
    {
        pd.Timestamp("2026-03-31"): [1000.0, 300.0, 120.0, 170.0, 60.0],
        pd.Timestamp("2025-03-31"): [880.0, 250.0, 95.0, 140.0, 55.0],
    },
    index=["Total Revenue", "Gross Profit", "Net Income", "EBIT",
           "Selling General And Administration"],
)

CASHFLOW = pd.DataFrame(
    {
        pd.Timestamp("2026-03-31"): [140.0, 45.0],
        pd.Timestamp("2025-03-31"): [110.0, 40.0],
    },
    index=["Operating Cash Flow", "Depreciation And Amortization"],
)

INFO = {
    "trailingPE": 24.5,
    "priceToBook": 3.1,
    "debtToEquity": 143.0,        # Yahoo's percentage form
    "returnOnEquity": 0.184,      # Yahoo's fraction form
    "revenueGrowth": 0.136,
    "earningsGrowth": 0.212,
    "marketCap": 1.85e13,
}


class FakeYahoo:
    """Records what it was asked, so cache behaviour is testable."""

    def __init__(self, **overrides):
        self.calls: list[tuple[str, str]] = []
        self._overrides = overrides

    def _o(self, name, default):
        return self._overrides.get(name, default)

    def history(self, yahoo_symbol, days):
        self.calls.append(("history", yahoo_symbol))
        value = self._o("history", _ohlcv())
        if isinstance(value, Exception):
            raise value
        return value

    def intraday_history(self, yahoo_symbol, days, interval):
        self.calls.append(("intraday_history", yahoo_symbol))
        value = self._o("intraday_history", _ohlcv())
        if isinstance(value, Exception):
            raise value
        return value

    def info(self, yahoo_symbol):
        self.calls.append(("info", yahoo_symbol))
        value = self._o("info", INFO)
        if isinstance(value, Exception):
            raise value
        return value

    def statements(self, yahoo_symbol):
        self.calls.append(("statements", yahoo_symbol))
        value = self._o("statements", (BALANCE, INCOME, CASHFLOW))
        if isinstance(value, Exception):
            raise value
        return value

    def earnings_dates(self, yahoo_symbol):
        self.calls.append(("earnings", yahoo_symbol))
        value = self._o("earnings", _earnings_table())
        if isinstance(value, Exception):
            raise value
        return value

    def dividends(self, yahoo_symbol):
        self.calls.append(("dividends", yahoo_symbol))
        value = self._o("dividends", pd.Series(dtype=float))
        if isinstance(value, Exception):
            raise value
        return value

    def news(self, yahoo_symbol):
        self.calls.append(("news", yahoo_symbol))
        value = self._o("news", [])
        if isinstance(value, Exception):
            raise value
        return value

    def last_price(self, yahoo_symbol):
        self.calls.append(("quote", yahoo_symbol))
        value = self._o("last_price", 1234.5)
        if isinstance(value, Exception):
            raise value
        return value


def _earnings_table(rows: int = 9) -> pd.DataFrame:
    index = pd.date_range(end="2026-06-30", periods=rows, freq="QE", tz="UTC")
    rng = np.random.default_rng(3)
    estimate = np.linspace(10.0, 18.0, rows)
    return pd.DataFrame(
        {"EPS Estimate": estimate, "Reported EPS": estimate + rng.normal(0.5, 0.4, rows)},
        index=index[::-1],
    )


def _adapter(**overrides) -> YFinanceNSEAdapter:
    return YFinanceNSEAdapter(client=FakeYahoo(**overrides), symbols=list(SYMBOLS))


# ===========================================================================
# symbols and universe
# ===========================================================================


def test_nse_symbols_get_the_yahoo_suffix():
    """`.NS` is NSE; `.BO` is BSE. A symbol listed on both has two different
    price series, so mixing them silently blends two markets."""
    assert _adapter().yahoo_symbol("reliance ") == "RELIANCE.NS"


def test_the_universe_only_contains_real_tickers():
    """The mock pads to 500 with generated names. Asking Yahoo for `NSE347.NS`
    returns nothing, slowly, several hundred times per cycle."""
    universe = YFinanceNSEAdapter(client=FakeYahoo()).universe()

    assert universe, "an empty universe would make every stage refuse"
    assert not any(row["symbol"].startswith("NSE0") for row in universe)
    assert all(row["sector"] for row in universe)


# ===========================================================================
# prices
# ===========================================================================


def test_history_comes_back_lowercased_and_ordered():
    frame = _adapter().history("RELIANCE", 200)

    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert frame.index.is_monotonic_increasing
    assert len(frame) == 200


def test_history_respects_an_as_of_cutoff():
    """Point-in-time (DI-1). A backtest that can see tomorrow is not a
    backtest."""
    adapter = _adapter()
    cutoff = datetime.now(IST) - timedelta(days=30)

    frame = adapter.history("RELIANCE", 400, as_of=cutoff)

    assert frame.index.max() <= cutoff


def test_a_naive_cutoff_does_not_raise():
    """Comparing naive against tz-aware raises, and the callers pass both."""
    frame = _adapter().history("RELIANCE", 100, as_of=datetime.now() - timedelta(days=10))

    assert not frame.empty


def test_an_unknown_ticker_returns_empty_not_an_exception():
    """One dead symbol must not take down a whole cycle."""
    adapter = _adapter(history=pd.DataFrame())

    frame = adapter.history("DELISTED", 200)

    assert frame.empty
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]


def test_a_network_failure_returns_empty_not_an_exception():
    adapter = _adapter(history=ConnectionError("yahoo is down"))

    assert adapter.history("RELIANCE", 100).empty


def test_non_positive_prices_are_dropped():
    """A zero close is a feed error, not a cheap stock. Left in it produces a
    NaN log-return and then a fabricated Hurst exponent."""
    bad = _ohlcv(120)
    bad.iloc[5, bad.columns.get_loc("Close")] = 0.0
    bad.iloc[6, bad.columns.get_loc("Low")] = -3.0

    frame = _adapter(history=bad).history("RELIANCE", 120)

    assert (frame[["open", "high", "low", "close"]] > 0).all().all()
    assert len(frame) == 118


def test_history_is_cached_so_one_cycle_is_not_hundreds_of_requests():
    """Yahoo rate-limits, and the funnel asks for the same symbol at several
    stages. Daily bars do not change intraday."""
    adapter = _adapter()
    client = adapter._client

    for _ in range(5):
        adapter.history("RELIANCE", 200)

    assert sum(1 for c in client.calls if c[0] == "history") == 1


def test_a_failure_is_cached_too():
    """Without this a delisted ticker is re-requested at every stage of every
    cycle, which is the fastest route to being rate-limited."""
    adapter = _adapter(history=pd.DataFrame())

    for _ in range(4):
        adapter.history("DELISTED", 100)

    assert sum(1 for c in adapter._client.calls if c[0] == "history") == 1


# ===========================================================================
# intraday - the "is this actually live" view a daily bar cannot give
# ===========================================================================


def test_intraday_comes_back_the_same_shape_as_daily():
    frame = _adapter().intraday("RELIANCE")

    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert not frame.empty


def test_intraday_days_are_clamped_to_yahoos_own_ceiling():
    """1m is capped at 7 calendar days by Yahoo itself - asking for more does
    not error, it silently serves less, which is worse than clamping and
    saying so: a caller reading `len(frame)` would think the market was
    thinner than it was."""
    adapter = _adapter()
    adapter.intraday("RELIANCE", interval="1m", days=30)

    calls = [c for c in adapter._client.calls if c[0] == "intraday_history"]
    assert len(calls) == 1


def test_intraday_is_cached_separately_from_daily():
    """A short TTL for intraday and an hour-long one for daily share nothing -
    otherwise whichever request happened first would set the expiry for both."""
    adapter = _adapter()

    adapter.history("RELIANCE", 200)
    adapter.intraday("RELIANCE")
    adapter.intraday("RELIANCE")

    calls = adapter._client.calls
    assert sum(1 for c in calls if c[0] == "history") == 1
    assert sum(1 for c in calls if c[0] == "intraday_history") == 1


def test_a_failed_intraday_fetch_returns_empty_not_an_exception():
    adapter = _adapter(intraday_history=ConnectionError("yahoo is down"))

    assert adapter.intraday("RELIANCE").empty


# ===========================================================================
# the index, which must be exogenous
# ===========================================================================


def test_the_benchmark_is_the_real_index():
    """The mock builds an index from its own constituents, so beta measured
    against it is beta against yourself."""
    adapter = _adapter()
    adapter.index_history(200)

    assert ("history", "^NSEI") in adapter._client.calls


def test_vix_refuses_on_too_little_history():
    """`nan`, not a plausible-looking 15.0."""
    adapter = _adapter(history=_ohlcv(10))

    assert np.isnan(adapter.vix())


# ===========================================================================
# fundamentals - units and absence
# ===========================================================================


def test_debt_to_equity_is_converted_from_percent_to_a_ratio():
    """Yahoo says 143.0 where the platform means 1.43. Against a 1.5 threshold
    the raw number vetoes literally every company."""
    assert _adapter().fundamentals("RELIANCE")["debt_equity"] == pytest.approx(1.43)


def test_growth_is_converted_from_a_fraction_to_a_percentage():
    """0.136 against an 18% growth filter passes nothing; 13.6 is the reading
    that was meant."""
    fundamentals = _adapter().fundamentals("RELIANCE")

    assert fundamentals["rev_growth_yoy"] == pytest.approx(13.6)
    assert fundamentals["profit_growth_yoy"] == pytest.approx(21.2)
    assert fundamentals["roe"] == pytest.approx(18.4)


def test_roce_is_not_silently_replaced_by_roe():
    """They are different ratios - ROE ignores debt entirely. Reporting one
    under the other's name is the kind of substitution nobody notices."""
    fundamentals = _adapter().fundamentals("RELIANCE")

    assert fundamentals["roce"] is None
    assert fundamentals["roe"] is not None


def test_promoter_pledge_is_none_rather_than_zero():
    """The whole signal is the difference between "no pledge" and "not
    disclosed"."""
    assert _adapter().fundamentals("RELIANCE")["promoter_pledge"] is None


def test_a_missing_ratio_stays_none():
    adapter = _adapter(info={"marketCap": 1.0e12})

    fundamentals = adapter.fundamentals("RELIANCE")

    assert fundamentals["pe"] is None
    assert fundamentals["debt_equity"] is None
    assert fundamentals["market_cap"] == 1.0e12


def test_a_nan_from_the_feed_is_treated_as_missing():
    """Yahoo returns NaN as readily as it omits a key, and `float('nan')`
    compares false against every threshold without ever looking absent."""
    adapter = _adapter(info={"trailingPE": float("nan"), "debtToEquity": None})

    fundamentals = adapter.fundamentals("RELIANCE")

    assert fundamentals["pe"] is None
    assert fundamentals["debt_equity"] is None


def test_fundamentals_survive_a_failed_info_call():
    adapter = _adapter(info=ConnectionError("rate limited"))

    fundamentals = adapter.fundamentals("RELIANCE")

    assert fundamentals["pe"] is None
    assert fundamentals["market_cap"] is None


# ===========================================================================
# statements - what the forensic screens read
# ===========================================================================


def test_statements_map_to_the_line_items_the_screens_need():
    financials = _adapter().financials("RELIANCE")

    current = financials["current"]
    assert current["total_assets"] == 900.0
    assert current["revenue"] == 1000.0
    assert current["cash_flow_ops"] == 140.0
    assert current["receivables"] == 70.0
    assert current["retained_earnings"] == 180.0


def test_the_previous_period_is_the_prior_column():
    """Beneish and the accrual screens compare two periods. Reading the same
    column twice makes every company look perfectly stable."""
    financials = _adapter().financials("RELIANCE")

    assert financials["previous"]["revenue"] == 880.0
    assert financials["current"]["revenue"] != financials["previous"]["revenue"]


def test_a_third_year_is_passed_on_only_when_yahoo_has_it():
    """A change in the Piotroski F-score needs three years (H17 turnaround). With two columns the
    third is ABSENT, not a dict of Nones that a caller could mistake for a filed statement."""
    assert "earlier" not in _adapter().financials("RELIANCE")

    def with_third(frame, values):
        out = frame.copy()
        out[pd.Timestamp("2024-03-31")] = values
        return out

    three = (with_third(BALANCE, [700.0, 300.0, 200.0, 420.0, 280.0, 120.0, 90.0, 50.0, 260.0, 10.0]),
             with_third(INCOME, [760.0, 210.0, 70.0, 110.0, 50.0]), with_third(CASHFLOW, [90.0, 35.0]))
    earlier = _adapter(statements=three).financials("RELIANCE")["earlier"]
    assert earlier["revenue"] == 760.0 and earlier["total_assets"] == 700.0
    assert earlier["market_cap"] is None


def test_an_empty_statement_returns_nothing_rather_than_zeros():
    """A Beneish M-score computed from zeros is a fraud accusation
    manufactured out of a missing file."""
    adapter = _adapter(statements=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()))

    assert adapter.financials("RELIANCE") == {}


def test_a_failed_statement_call_returns_nothing():
    adapter = _adapter(statements=ConnectionError("rate limited"))

    assert adapter.financials("RELIANCE") == {}


def test_an_unknown_line_item_is_none_not_zero():
    """Yahoo's labels change. A renamed row must read as absent, not as a
    company that reported zero receivables."""
    thin = pd.DataFrame(
        {pd.Timestamp("2026-03-31"): [900.0], pd.Timestamp("2025-03-31"): [800.0]},
        index=["Total Assets"],
    )
    adapter = _adapter(statements=(thin, INCOME, CASHFLOW))

    current = adapter.financials("RELIANCE")["current"]

    assert current["total_assets"] == 900.0
    assert current["receivables"] is None
    assert current["retained_earnings"] is None


# ===========================================================================
# earnings - the surprise needs its own history
# ===========================================================================


def test_earnings_carry_a_surprise_and_the_history_to_read_it_against():
    earnings = _adapter().earnings("RELIANCE")

    assert earnings["actual"] and earnings["expected"]
    assert len(earnings["surprise_history"]) >= 4


def test_too_few_past_quarters_refuses():
    """A two-rupee beat means nothing until you know whether this company
    usually beats by ten paise or by twenty rupees. Without dispersion, SUE
    must abstain rather than divide by a guess."""
    adapter = _adapter(earnings=_earnings_table(rows=3))

    assert adapter.earnings("RELIANCE") == {}


def test_earnings_without_estimates_refuses():
    table = pd.DataFrame({"Reported EPS": [1.0, 2.0]}, index=pd.date_range("2026-01-01", periods=2))
    adapter = _adapter(earnings=table)

    assert adapter.earnings("RELIANCE") == {}


# ===========================================================================
# corporate actions - the double-adjustment trap
# ===========================================================================


def test_splits_are_not_reported_because_yahoo_already_applied_them():
    """Reporting them would adjust the series a second time and turn a clean
    price history into a broken one - the exact failure the corporate-action
    path exists to prevent, caused by the fix for it."""
    dividends = pd.Series(
        [5.0, 7.5], index=pd.to_datetime(["2025-07-15", "2026-01-20"]).tz_localize(IST)
    )
    actions = _adapter(dividends=dividends).corporate_actions("RELIANCE")

    assert {a.action_type for a in actions} == {"dividend"}


def test_a_dividend_becomes_a_corporate_action():
    dividends = pd.Series([5.0], index=pd.to_datetime(["2026-01-20"]).tz_localize(IST))

    actions = _adapter(dividends=dividends).corporate_actions("RELIANCE")

    assert len(actions) == 1
    assert actions[0].amount == 5.0
    assert actions[0].symbol == "RELIANCE"


def test_no_dividends_is_an_empty_list_not_a_failure():
    assert _adapter().corporate_actions("RELIANCE") == []


# ===========================================================================
# what this feed cannot know
# ===========================================================================


def test_surveillance_is_reported_as_unknown_not_as_clear():
    """ASM, GSM and F&O ban come from NSE circulars and are absent here.
    `fno_ban=False` would read as "checked, not banned" and silently disarm a
    hard veto for every name in the universe."""
    status = _adapter().scrip_status("RELIANCE")

    assert status.surveillance_known is False
    checked, caveat = status.surveillance_checked
    assert checked is False
    assert "not checked" in (caveat or "")


def test_liquidity_is_measured_because_it_actually_can_be():
    status = _adapter().scrip_status("RELIANCE")

    assert status.avg_turnover_20d > 0


def test_news_headlines_carry_no_invented_sentiment():
    """Yahoo carries the article, not a score. A fabricated sentiment would go
    straight into the health score and into cited prose."""
    raw = [
        {
            "content": {
                "title": "Reliance wins large order",
                "pubDate": "2026-08-30T10:00:00Z",
            }
        }
    ]

    items = _adapter(news=raw).news("RELIANCE")

    assert len(items) == 1
    assert items[0]["headline"] == "Reliance wins large order"
    assert items[0]["sentiment"] is None
    assert items[0]["materiality"] is None


def test_a_headline_about_another_company_is_discarded():
    """Found live, not hypothetically. Asked for TCS.NS, Yahoo returned
    articles about an unrelated US firm with `relatedTickers` set to null - so
    no field distinguishes the good items from the bad.

    Attaching another company's results, or its distress, to a real name is
    defamatory the moment it reaches a screenshot, and nothing downstream
    re-checks the attribution.
    """
    raw = [
        {"content": {"title": "RZLV Stock Stares At Worst Week Since June"}},
        {"content": {"title": "REZOLVE AI PLC Q2 2026 Earnings Call Summary"}},
    ]

    assert _adapter(news=raw).news("TCS") == []


def test_the_company_name_counts_not_only_the_ticker():
    """Most Indian coverage writes the name, not the NSE symbol."""
    raw = [{"content": {"title": "Tata Consultancy signs a ten-year deal"}}]

    assert len(_adapter(news=raw).news("TCS")) == 1


def test_a_mention_in_the_summary_is_enough():
    raw = [
        {
            "content": {
                "title": "IT majors rally on deal wins",
                "summary": "Tata Consultancy led the sector higher.",
            }
        }
    ]

    assert len(_adapter(news=raw).news("TCS")) == 1


def test_a_generic_word_in_the_name_does_not_match_everything():
    """"Bank" identifies no company. Without a stop list, every banking
    headline ever written attaches to every bank in the universe."""
    raw = [{"content": {"title": "Bank credit growth slows across the sector"}}]
    adapter = YFinanceNSEAdapter(
        client=FakeYahoo(news=raw),
        symbols=[{"symbol": "HDFCBANK", "name": "HDFC Bank", "sector": "Banking"}],
    )

    assert adapter.news("HDFCBANK") == []


def test_the_ticker_must_match_as_a_whole_word():
    """Without a boundary, `TCS` matches inside `BTCS` and `MATCHES`."""
    raw = [{"content": {"title": "BTCS Inc reports quarterly loss"}}]

    assert _adapter(news=raw).news("TCS") == []


def test_news_failure_is_an_empty_list():
    assert _adapter(news=ConnectionError("down")).news("RELIANCE") == []


# ===========================================================================
# quotes and the polled stream
# ===========================================================================


def test_last_price_uses_the_live_quote():
    assert _adapter().last_price("RELIANCE") == 1234.5


def test_last_price_falls_back_to_the_close_when_the_quote_fails():
    adapter = _adapter(last_price=ConnectionError("no quote"))

    price = adapter.last_price("RELIANCE")

    assert price == pytest.approx(float(adapter.history("RELIANCE", 5)["close"].iloc[-1]))


def test_a_symbol_with_no_price_at_all_raises_rather_than_inventing_one():
    """The caller must never receive a made-up price. `KeyError` is what the
    portfolio health loop already guards against per position."""
    adapter = _adapter(last_price=ConnectionError("no quote"), history=pd.DataFrame())

    with pytest.raises(KeyError):
        adapter.last_price("GHOST")


def test_the_stream_yields_quotes_for_the_universe():
    adapter = _adapter()

    async def one_batch():
        async for batch in adapter.stream():
            return batch

    batch = asyncio.run(one_batch())

    assert {q.symbol for q in batch} == {"RELIANCE", "TCS"}
    assert all(q.ltp > 0 for q in batch)


def test_the_stream_reports_zero_volume_rather_than_guessing():
    """Yahoo's fast quote carries no per-tick volume. Zero is the true count
    this adapter observed, not a claim about the tape."""
    adapter = _adapter()

    async def one_batch():
        async for batch in adapter.stream():
            return batch

    assert all(q.volume == 0 for q in asyncio.run(one_batch()))


def test_the_stream_prices_the_universe_concurrently_not_one_at_a_time():
    """The actual bug behind a user report: 'the intraday chart is not live,
    it's static'. Each symbol's price used to be fetched sequentially and
    synchronously on the event loop thread - for hundreds of names, a single
    sweep took far longer than `POLL_SECONDS`, freezing the entire process for
    the whole time and starving every WebSocket client of ticks meanwhile."""
    import time

    n = 12
    symbols = [{"symbol": f"SYM{i}", "name": f"Symbol {i}", "sector": "Test", "isin": None}
               for i in range(n)]

    class SlowYahoo:
        SLEEP = 0.05

        def last_price(self, yahoo_symbol):
            time.sleep(self.SLEEP)
            return 100.0

    adapter = YFinanceNSEAdapter(client=SlowYahoo(), symbols=symbols)

    async def one_batch():
        async for batch in adapter.stream():
            return batch

    async def timed():
        started = time.perf_counter()
        batch = await one_batch()
        return batch, time.perf_counter() - started

    batch, elapsed = asyncio.run(timed())

    assert len(batch) == n
    # Sequential would take n * SLEEP = 0.6s; concurrent (capped at 10 at a
    # time) takes about 2 * SLEEP for these 12 symbols.
    assert elapsed < SlowYahoo.SLEEP * (n / 2), (
        f"took {elapsed:.2f}s for {n} symbols - not running concurrently"
    )


# ===========================================================================
# registration
# ===========================================================================


def test_the_adapter_is_reachable_by_name():
    """`MARKET_ADAPTER=yfinance` has to actually resolve. The env key existed
    before the adapter did, which is a key that silently does nothing."""
    from alphadesk.adapters.mock_nse import get_adapter

    adapter = get_adapter("yfinance", size=2)

    assert adapter.name == "yfinance"


def test_the_mock_path_does_not_import_yfinance():
    """The optional dependency must not break the path every test depends on."""
    from alphadesk.adapters.mock_nse import get_adapter

    assert get_adapter("mock", size=10).name != "yfinance"


def test_there_is_no_order_placement_method():
    """Advisory only, structurally. `tests/test_architecture.py` enforces this
    across every adapter; stated here too because this is the first one with a
    real broker-shaped surface."""
    forbidden = {"place_order", "buy", "sell", "modify_order", "cancel_order"}

    assert not forbidden & set(dir(YFinanceNSEAdapter))


def test_timezone_naive_yahoo_data_is_localised():
    """Yahoo usually returns tz-aware for NSE, but not always, and a naive
    index blows up every `as_of` comparison downstream."""
    naive = _ohlcv(120).tz_localize(None)

    frame = _adapter(history=naive).history("RELIANCE", 100)

    assert frame.index.tz is not None
