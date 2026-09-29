"""History is fetched once per symbol and in batches (NEXT_FIXES S-2, S-7).

Measured on real Yahoo: the first query after a restart walked ~500 names one HTTP request at a time
(~21-27 s), and every caller asking for a different window (5, 25, 180, 260, 400 bars) made its own
request for the same stock. Two failures matter: a shorter window must never trigger a second
download, and a batch that loses a name must not lose the name silently - it falls back to the
single-symbol path, and a genuinely missing name is still 'no history', never a fabricated frame.
"""

from __future__ import annotations

import pandas as pd

from alphadesk.adapters.yfinance_nse import IST, YFinanceNSEAdapter
from tests.test_yfinance_adapter import _ohlcv

SYMS = [{"symbol": s, "name": s, "sector": "T", "isin": None} for s in ("AAA", "BBB", "CCC")]


class Yahoo:
    def __init__(self, batch_missing=(), batch_raises=False):
        self.single: list[tuple[str, int]] = []
        self.batches: list[tuple[list[str], int]] = []
        self.batch_missing = set(batch_missing)
        self.batch_raises = batch_raises

    def history(self, yahoo_symbol, days):
        self.single.append((yahoo_symbol, days))
        return _ohlcv(max(days, 30))

    def history_batch(self, yahoo_symbols, days):
        self.batches.append((list(yahoo_symbols), days))
        if self.batch_raises:
            raise RuntimeError("yahoo said no")
        return {y: _ohlcv(max(days, 30)) for y in yahoo_symbols if y not in self.batch_missing}


def _adapter(client):
    return YFinanceNSEAdapter(client=client, symbols=SYMS)


def test_a_shorter_window_is_sliced_from_the_longer_one_not_downloaded_again():
    """The waste S-2 removes: 5, 25, 180 and 400 bars of one stock were four requests."""
    yahoo = Yahoo()
    a = _adapter(yahoo)
    long_ = a.history("AAA", 400)
    short = a.history("AAA", 25)
    assert len(yahoo.single) == 1, yahoo.single
    assert len(long_) == 400 and len(short) == 25
    assert short.index.equals(long_.index[-25:]) and (short["close"].values == long_["close"].values[-25:]).all()


def test_a_longer_window_than_cached_is_fetched_and_then_serves_the_shorter_ones():
    yahoo = Yahoo()
    a = _adapter(yahoo)
    a.history("AAA", 25)
    a.history("AAA", 400)
    a.history("AAA", 180)
    assert [d for _, d in yahoo.single] == [25, 400]


def test_as_of_still_cuts_a_sliced_window():
    """Point-in-time reads must not see past as_of because the cache holds a longer frame."""
    yahoo = Yahoo()
    a = _adapter(yahoo)
    full = a.history("AAA", 400)
    cutoff = full.index[-10].to_pydatetime()
    cut = a.history("AAA", 400, as_of=cutoff)
    assert cut.index.max() <= pd.Timestamp(cutoff) and len(yahoo.single) == 1


def test_a_missing_name_is_cached_as_missing_and_not_refetched_for_a_shorter_window():
    class Empty(Yahoo):
        def history(self, yahoo_symbol, days):
            self.single.append((yahoo_symbol, days))
            return pd.DataFrame()

    yahoo = Empty()
    a = _adapter(yahoo)
    assert a.history("AAA", 400).empty and a.history("AAA", 25).empty
    assert len(yahoo.single) == 1


def test_the_batch_makes_one_call_per_chunk_and_later_reads_hit_the_cache():
    yahoo = Yahoo()
    a = _adapter(yahoo)
    a.prefetch_history(["AAA", "BBB", "CCC"], 400)
    for s in ("AAA", "BBB", "CCC"):
        assert len(a.history(s, 400)) == 400
    assert len(yahoo.batches) == 1 and yahoo.single == []
    assert sorted(yahoo.batches[0][0]) == ["AAA.NS", "BBB.NS", "CCC.NS"]


def test_a_large_universe_is_split_into_bounded_chunks():
    from alphadesk.adapters import yfinance_nse as mod

    yahoo = Yahoo()
    syms = [{"symbol": f"S{i}", "name": "n", "sector": "T", "isin": None} for i in range(mod.BATCH_SIZE * 2 + 1)]
    a = YFinanceNSEAdapter(client=yahoo, symbols=syms)
    a.prefetch_history([s["symbol"] for s in syms], 400)
    assert len(yahoo.batches) == 3 and max(len(b) for b, _ in yahoo.batches) == mod.BATCH_SIZE


def test_a_name_the_batch_lost_falls_back_to_the_single_path():
    yahoo = Yahoo(batch_missing={"BBB.NS"})
    a = _adapter(yahoo)
    a.prefetch_history(["AAA", "BBB", "CCC"], 400)
    assert len(a.history("BBB", 400)) == 400
    assert yahoo.single == [("BBB.NS", 400)], "only the lost name is fetched singly"


def test_a_batch_that_fails_outright_leaves_every_name_to_the_single_path():
    yahoo = Yahoo(batch_raises=True)
    a = _adapter(yahoo)
    a.prefetch_history(["AAA", "BBB"], 400)
    assert len(a.history("AAA", 400)) == 400 and len(yahoo.single) == 1


def test_an_empty_frame_in_a_batch_is_not_cached_as_a_fetched_answer():
    """A name absent from the batch could be a batch hiccup: it gets its own single request."""
    class Blank(Yahoo):
        def history_batch(self, yahoo_symbols, days):
            self.batches.append((list(yahoo_symbols), days))
            return {y: pd.DataFrame() for y in yahoo_symbols}

    yahoo = Blank()
    a = _adapter(yahoo)
    a.prefetch_history(["AAA"], 400)
    a.history("AAA", 400)
    assert len(yahoo.single) == 1


def test_a_client_without_batch_support_is_simply_not_prefetched():
    class Old:
        def history(self, yahoo_symbol, days):
            return _ohlcv(300)

    a = YFinanceNSEAdapter(client=Old(), symbols=SYMS)
    a.prefetch_history(["AAA"], 400)
    assert len(a.history("AAA", 400)) == 300


def test_the_cycle_prefetches_before_it_fans_out():
    """The wiring: a prefetch nobody calls is a batch path that never runs."""
    import inspect

    from alphadesk.services import cycle

    src = inspect.getsource(cycle)
    assert "prefetch_history" in src, "cycle.py never calls the adapter's batch prefetch"
    assert src.index("prefetch_history") < src.index("adjusted_history(adapter, symbol, 400)")


def test_the_yahoo_client_parses_a_grouped_download():
    from alphadesk.adapters.yfinance_nse import YahooClient

    idx = pd.date_range(end="2026-09-28", periods=5, freq="D", tz=IST)
    cols = pd.MultiIndex.from_product([["AAA.NS", "BBB.NS"], ["Open", "High", "Low", "Close", "Volume"]])
    raw = pd.DataFrame(1.0, index=idx, columns=cols)
    raw[("BBB.NS", "Close")] = float("nan")   # a name Yahoo had nothing for
    raw[("BBB.NS", "Open")] = float("nan")
    raw[("BBB.NS", "High")] = float("nan")
    raw[("BBB.NS", "Low")] = float("nan")
    raw[("BBB.NS", "Volume")] = float("nan")

    client = YahooClient.__new__(YahooClient)

    class YF:
        calls = []

        @staticmethod
        def download(tickers, **kw):
            YF.calls.append((tickers, kw))
            return raw

    client._yf = YF
    out = client.history_batch(["AAA.NS", "BBB.NS"], 400)
    assert set(out) == {"AAA.NS"}, "an all-NaN column is 'no data', not a frame of NaNs"
    assert YF.calls[0][1]["auto_adjust"] is False and YF.calls[0][1]["group_by"] == "ticker"
