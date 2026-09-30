"""Evidence for QUERY_ROUTING §9: is there a REAL dividend-history source and a REAL listing-date
source on the feed we already use (Yahoo, personal-use decision)? (H10, H11)

    python scripts/verify_data_sources.py

Needs network. Prints one JSON object and writes nothing. It only reads; it fabricates nothing, and
"no data" is reported as "no data", never as "pays no dividend" / "listed long ago".

What each check can and cannot prove is printed with it. Known facts below are public and were
written down BEFORE looking at the feed's answers:

* known payers: large NSE names that paid dividends in each of the last three years;
* known non-payers: names that paid none in that period (the loss-making, the recently listed);
* known IPO listing dates: the first day of trading on NSE, from the exchange's public record.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphadesk.adapters.yfinance_nse import YahooClient  # noqa: E402

PAYERS = ["ITC", "COALINDIA", "ONGC", "POWERGRID", "HINDUNILVR", "INFY", "TCS", "IOC", "NTPC", "VEDL"]
NON_PAYERS = ["IDEA", "YESBANK", "SUZLON", "PAYTM", "NYKAA", "DELHIVERY", "POLICYBZR", "RPOWER",
              "JPPOWER", "ZOMATO"]
LISTED = {                                   # symbol -> first NSE trading day
    "IRFC": "2021-01-29", "ZOMATO": "2021-07-23", "NYKAA": "2021-11-10", "POLICYBZR": "2021-11-15",
    "PAYTM": "2021-11-18", "LICI": "2022-05-17", "DELHIVERY": "2022-05-24", "IREDA": "2023-11-29",
    "TATATECH": "2023-11-30", "MAZDOCK": "2020-10-12",
}
LONG_LISTED = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ITC", "SBIN", "LT", "ONGC", "NTPC", "MARUTI"]


def ys(symbol: str) -> str:
    return f"{symbol}.NS"


def dividends(client: YahooClient, symbol: str) -> dict:
    try:
        series = client.dividends(ys(symbol))
    except Exception as exc:                 # a failure is "no answer", not "no dividends"
        return {"symbol": symbol, "answered": False, "error": str(exc)[:80]}
    if series is None or len(series) == 0:
        return {"symbol": symbol, "answered": True, "count": 0}
    idx = [str(i)[:10] for i in series.index]
    per_year: dict[str, float] = {}
    for stamp, amount in series.items():
        per_year[str(stamp)[:4]] = round(per_year.get(str(stamp)[:4], 0.0) + float(amount), 2)
    return {"symbol": symbol, "answered": True, "count": len(series), "first": idx[0], "last": idx[-1],
            "per_year": {k: per_year[k] for k in sorted(per_year)[-4:]}}


def first_trade(client: YahooClient, symbol: str) -> dict:
    try:
        info = client.info(ys(symbol))
    except Exception as exc:
        return {"symbol": symbol, "answered": False, "error": str(exc)[:80]}
    epoch = info.get("firstTradeDateEpochUtc") or info.get("firstTradeDateMilliseconds")
    if epoch is None:
        return {"symbol": symbol, "answered": True, "first_trade": None}
    seconds = epoch / 1000.0 if epoch > 1e11 else float(epoch)
    return {"symbol": symbol, "answered": True,
            "first_trade": datetime.fromtimestamp(seconds, tz=timezone.utc).date().isoformat()}


def main() -> dict:
    client = YahooClient()
    out: dict = {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    payers = [dividends(client, s) for s in PAYERS]
    non_payers = [dividends(client, s) for s in NON_PAYERS]
    out["dividends"] = {
        "known_payers": payers, "known_non_payers": non_payers,
        "payers_with_history": sum(1 for r in payers if r.get("count", 0) > 0),
        "payers_answered_empty": [r["symbol"] for r in payers if r["answered"] and r.get("count") == 0],
        "non_payers_empty": sum(1 for r in non_payers if r["answered"] and r.get("count") == 0),
        "non_payers_with_dividends": [r["symbol"] for r in non_payers if r.get("count", 0) > 0],
        "no_answer": [r["symbol"] for r in payers + non_payers if not r["answered"]],
    }

    rows, exact = [], 0
    for symbol, truth in LISTED.items():
        got = first_trade(client, symbol)
        got["nse_first_trading_day"] = truth
        got["exact"] = got.get("first_trade") == truth
        exact += got["exact"]
        rows.append(got)
    old = [first_trade(client, s) for s in LONG_LISTED]
    five_years_ago = datetime.now(timezone.utc).replace(year=datetime.now(timezone.utc).year - 5).date().isoformat()
    out["listing_date"] = {
        "recent_ipos": rows, "exact_matches": exact, "of": len(rows),
        "long_listed": old,
        "long_listed_wrongly_recent": [r["symbol"] for r in old if (r.get("first_trade") or "0000") > five_years_ago],
        "long_listed_missing": [r["symbol"] for r in old if not r.get("first_trade")],
        "note": "first_trade is the first day Yahoo has a price for, which is the listing day only "
                "for a company whose whole trading history Yahoo holds",
    }
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=str))
