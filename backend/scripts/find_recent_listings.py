"""Evidence for P-7: which REAL, recently listed NSE companies can the universe add, and what became
of the universe's unservable tickers? Every symbol comes out of a data source at run time.

    python scripts/find_recent_listings.py              # the procedure
    python scripts/find_recent_listings.py --check-core # also calibrate the sector table on _CORE

Needs network. Read-only: prints one JSON object and writes nothing. No symbol is typed into this
file; a model suggesting tickers is exactly what P-7 forbids (CLAUDE.md, "filter the real universe;
never generate from it").

Procedure, each step counted in the output:

1. **Source.** Yahoo's equity screener, every quote on exchange ``NSI`` (NSE), paged by market cap.
   Each quote carries Yahoo's ``firstTradeDateMilliseconds``, ``marketCap``, ``longName`` and, for a
   renamed company, ``prevName``. (Yahoo was accepted by the owner for personal use; the NSE's own
   equity list was NOT fetched because its terms have not been reviewed.)
2. **Age.** Listed within ``preset.startup``'s ``max_listing_years`` (5) by ``new_listing.listed_within``,
   the same calendar rule the product applies. No first-trade date is unknown and is dropped.
3. **Size floor.** Market cap at least AMFI's mid-cap cut-off (the 250th company) from
   ``data/reference/amfi_size_bands.json``. Approximate: AMFI ranks on a six-month average across
   exchanges; this compares Yahoo's current NSE market cap against that number.
4. **Verified through the product's adapter** (``YFinanceNSEAdapter``): at least
   ``SHORT_HISTORY_MIN_BARS`` (64) real daily bars, a listing date within the same 5 years, and a
   non-empty company name.
5. **Sector.** Yahoo's industry is mapped to the universe's 15 sectors by ``SECTOR_TABLE`` below, a
   fixed table. An industry the table does not name is NOT guessed: the company is not added.
   ``OWNER_SECTOR`` re-files a few named universe symbols whose Yahoo industry is broader than the
   sector (the owner's classification, written down).
6. **New sectors, any age.** For ``NEW_SECTORS`` only, older companies above the same size floor are
   put through the same adapter check without the age rule (the hand-built universe left them out
   because no sector fitted them).

Separately, every ``_CORE`` symbol that Yahoo can no longer serve is looked for under a new symbol in
the same screener pull (``SUCCESSOR RULE`` below).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphadesk.adapters.universe import _CORE, SECTORS  # noqa: E402
from alphadesk.adapters.yfinance_nse import YahooClient, YFinanceNSEAdapter  # noqa: E402
from alphadesk.algo.new_listing import listed_within  # noqa: E402
from alphadesk.compute.indicators import SHORT_HISTORY_MIN_BARS  # noqa: E402
from alphadesk.data.size_bands import load_cutoffs  # noqa: E402
from alphadesk.domain.concepts import CATALOGUE  # noqa: E402

YEARS = CATALOGUE["preset.startup"].max_listing_years
HISTORY_DAYS = 400
PAGE = 250                      # Yahoo's screener maximum per request
PAUSE_SECONDS = 0.4             # between single-symbol calls: Yahoo throttles bursts
CRORE = 1e7

# ------------------------------------------------------------------------------------------------
# SECTOR_TABLE: Yahoo industry -> universe sector. Fixed and reviewable; judgement, written down once.
# An industry absent from this table is "unmapped" and its companies are not added. Keys are Yahoo's
# industry names as yfinance lists them (dashes and punctuation are normalised before comparison);
# the script reports any key yfinance does not know, so a typo cannot silently map nothing.
# Choices that follow the existing hand-built universe rather than a textbook: cement ("Building
# Materials") is Infra (UltraTech, Ambuja are), "Luxury Goods" is Consumer Durables (Titan is),
# agrochemicals are Chemicals (UPL is), gas utilities are Energy (GAIL is). Pharma means drug makers
# only (owner, 2026-10-05): hospitals, diagnostics and devices are Healthcare Services, and internet
# retail and content are Internet & Consumer Tech. Deliberately unmapped (no universe sector fits):
# retail stores, restaurants, hotels, travel, media, education, apparel, textiles, logistics,
# airlines, conglomerates, electronic components / EMS, REITs, shell companies, and the healthcare
# industries the owner did not name (drug distribution, health information services).
# ------------------------------------------------------------------------------------------------
SECTOR_TABLE: dict[str, tuple[str, ...]] = {
    "Banking": ("Banks - Diversified", "Banks - Regional"),
    "Financials": (
        "Insurance - Life", "Insurance - Diversified", "Insurance - Property & Casualty",
        "Insurance - Reinsurance", "Insurance - Specialty", "Insurance Brokers", "Credit Services",
        "Capital Markets", "Asset Management", "Mortgage Finance", "Financial Conglomerates",
        "Financial Data & Stock Exchanges",
    ),
    "IT": ("Information Technology Services", "Software - Application", "Software - Infrastructure"),
    "Energy": (
        "Oil & Gas Integrated", "Oil & Gas Refining & Marketing", "Oil & Gas E&P",
        "Oil & Gas Midstream", "Oil & Gas Equipment & Services", "Oil & Gas Drilling",
        "Thermal Coal", "Uranium", "Utilities - Regulated Gas",
    ),
    "Power": (
        "Utilities - Regulated Electric", "Utilities - Independent Power Producers",
        "Utilities - Renewable", "Utilities - Diversified",
    ),
    "FMCG": (
        "Household & Personal Products", "Packaged Foods", "Beverages - Non-Alcoholic",
        "Beverages - Brewers", "Beverages - Wineries & Distilleries", "Tobacco", "Confectioners",
        "Farm Products", "Food Distribution",
    ),
    "Auto": ("Auto Manufacturers", "Auto Parts", "Recreational Vehicles"),
    "Pharma": (
        "Drug Manufacturers - General", "Drug Manufacturers - Specialty & Generic", "Biotechnology",
    ),
    "Healthcare Services": (
        "Medical Care Facilities", "Diagnostics & Research", "Medical Instruments & Supplies",
        "Medical Devices",
    ),
    "Internet & Consumer Tech": ("Internet Retail", "Internet Content & Information"),
    "Metals": (
        "Steel", "Aluminum", "Copper", "Other Industrial Metals & Mining", "Gold", "Silver",
        "Other Precious Metals & Mining", "Coking Coal",
    ),
    "Chemicals": ("Specialty Chemicals", "Chemicals", "Agricultural Inputs"),
    "Infra": (
        "Building Materials", "Engineering & Construction", "Infrastructure Operations",
        "Airports & Air Services",
    ),
    "Realty": (
        "Real Estate - Development", "Real Estate - Diversified", "Real Estate Services",
        "Residential Construction",
    ),
    "Telecom": ("Telecom Services",),
    "Consumer Durables": ("Furnishings, Fixtures & Appliances", "Consumer Electronics", "Luxury Goods"),
    "Capital Goods": (
        "Specialty Industrial Machinery", "Electrical Equipment & Parts",
        "Farm & Heavy Construction Machinery", "Aerospace & Defense", "Metal Fabrication",
        "Tools & Accessories", "Building Products & Equipment", "Solar",
    ),
}


def norm(text: str | None) -> str:
    """Yahoo writes 'Banks—Regional' in one place and 'Banks - Regional' in another."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


INDUSTRY_TO_SECTOR: dict[str, str] = {}
for _sector, _industries in SECTOR_TABLE.items():
    for _industry in _industries:
        assert norm(_industry) not in INDUSTRY_TO_SECTOR, f"{_industry} mapped twice"
        INDUSTRY_TO_SECTOR[norm(_industry)] = _sector
assert set(SECTOR_TABLE) <= set(SECTORS), "the table may only map into the universe's sectors"


# The owner's classification of named companies whose Yahoo industry is broader than the sector:
# Paytm is "software", PB Fintech an insurance broker, Groww a capital-markets firm, Lenskart a
# medical-supplies maker, yet each is a consumer internet platform (owner, 2026-10-05). Keyed by
# symbols that are ALREADY in the universe, found and verified by an earlier run; an entry only
# re-files a symbol the data returned and can never add one.
OWNER_SECTOR: dict[str, str] = {
    "PAYTM": "Internet & Consumer Tech",
    "POLICYBZR": "Internet & Consumer Tech",
    "GROWW": "Internet & Consumer Tech",
    "LENSKART": "Internet & Consumer Tech",
}
assert set(OWNER_SECTOR.values()) <= set(SECTORS)

# Sectors created after the hand-built universe. Its established companies in these industries were
# left out only because no sector fitted them, so for these sectors alone the same size floor and
# adapter check run on companies of ANY age, not just recent listings.
NEW_SECTORS = ("Internet & Consumer Tech", "Healthcare Services")


def map_sector(industry: str | None, symbol: str | None = None) -> str | None:
    if symbol in OWNER_SECTOR:
        return OWNER_SECTOR[symbol]
    return INDUSTRY_TO_SECTOR.get(norm(industry))


# ------------------------------------------------------------------------------------------------
# SUCCESSOR RULE for a _CORE symbol Yahoo no longer serves. Name tokens: lower-case words with
# "limited"/"ltd"/"the" dropped; the key is the first two tokens. Among NSE quotes in the pull that
# are not already in _CORE: (1) quotes whose PREVIOUS name has the old name's key (the renamed
# entity itself); if exactly one, that is the successor. Otherwise (2) quotes whose CURRENT name has
# the key; if exactly one, that is the successor. None or several: reported, nothing replaced.
# ------------------------------------------------------------------------------------------------
_DROP = {"limited", "ltd", "the"}


def name_key(name: str | None) -> tuple[str, ...]:
    return tuple(t for t in norm(name).split() if t not in _DROP)[:2]


def clean_name(long_name: str) -> str:
    return re.sub(r"\s+(limited|ltd\.?)$", "", long_name.strip(), flags=re.IGNORECASE)


class Client(YahooClient):
    """The production client, plus one retry and a per-run memo so a symbol is asked once."""

    def __init__(self) -> None:
        super().__init__()
        self._memo: dict[str, dict] = {}
        self.calls = 0

    def _twice(self, fn, empty):
        for attempt in (1, 2):
            self.calls += 1
            try:
                out = fn()
                if not empty(out) or attempt == 2:
                    return out
            except Exception:
                if attempt == 2:
                    raise
            time.sleep(2.0)
        return None  # pragma: no cover

    def info(self, yahoo_symbol: str) -> dict:
        if yahoo_symbol not in self._memo:
            time.sleep(PAUSE_SECONDS)
            self._memo[yahoo_symbol] = self._twice(lambda: super(Client, self).info(yahoo_symbol),
                                                   lambda d: not d or "longName" not in d)
        return self._memo[yahoo_symbol]

    def history(self, yahoo_symbol: str, days: int):
        time.sleep(PAUSE_SECONDS)
        return self._twice(lambda: super(Client, self).history(yahoo_symbol, days),
                           lambda f: f is None or len(f) == 0)

    def screen_nse(self) -> tuple[list[dict], int | None]:
        yf = self._yf
        query = yf.EquityQuery("eq", ["exchange", "NSI"])
        quotes: list[dict] = []
        total: int | None = None
        offset = 0
        while True:
            page = self._twice(
                lambda: yf.screen(query, offset=offset, size=PAGE, sortField="intradaymarketcap",
                                  sortAsc=False),
                lambda r: not r or not r.get("quotes"))
            got = (page or {}).get("quotes") or []
            total = (page or {}).get("total", total)
            quotes += got
            offset += len(got)
            if not got or (total is not None and offset >= total):
                return quotes, total
            time.sleep(1.0)


def first_trade(quote: dict) -> date | None:
    ms = quote.get("firstTradeDateMilliseconds")
    if not isinstance(ms, (int, float)):
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).date()


def base_symbol(quote: dict) -> str | None:
    sym = str(quote.get("symbol") or "")
    return sym[: -len(".NS")] if sym.endswith(".NS") else None


def verify(adapter: YFinanceNSEAdapter, client: Client, symbol: str, today: date,
           need_recent: bool) -> dict:
    """The adapter's own answers: bars, listing date, name, and the mapped sector."""
    bars = len(adapter.history(symbol, HISTORY_DAYS))
    listed = adapter.listing_date(symbol)
    info = client.info(adapter.yahoo_symbol(symbol)) or {}
    long_name = (info.get("longName") or info.get("shortName") or "").strip()
    industry = info.get("industry")
    row = {"symbol": symbol, "bars": bars, "listing_date": listed.isoformat() if listed else None,
           "name": clean_name(long_name) if long_name else None, "yahoo_sector": info.get("sector"),
           "yahoo_industry": industry, "sector": map_sector(industry, symbol)}
    reasons = []
    if bars < SHORT_HISTORY_MIN_BARS:
        reasons.append(f"{bars} daily bars from the adapter, need {SHORT_HISTORY_MIN_BARS}")
    if need_recent and listed_within(listed, today, YEARS) is not True:
        reasons.append(f"adapter listing date {row['listing_date']} is not within {YEARS} years")
    if not long_name:
        reasons.append("no company name from Yahoo")
    if row["sector"] is None:
        reasons.append(f"industry {industry!r} (Yahoo sector {info.get('sector')!r}) is not in "
                       f"SECTOR_TABLE: no deterministic sector")
    row["verified"] = not reasons
    if reasons:
        row["reasons"] = reasons
    return row


def main(check_core: bool) -> dict:
    today = datetime.now(timezone.utc).date()
    cutoffs = load_cutoffs()
    if cutoffs is None:
        return {"blocked": "AMFI size-band reference unusable; no size floor, nothing done"}
    floor_inr = cutoffs.mid_min_cr * CRORE
    client = Client()
    core = {s: (n, sec) for s, n, sec in _CORE}
    out: dict = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Yahoo equity screener (yfinance.screen, EquityQuery exchange == NSI), all pages",
        "not_used": "NSE equity list (nseindia.com): terms not reviewed by the owner",
        "rules": {
            "listed_within_years": YEARS,
            "size_floor": f">= Rs {cutoffs.mid_min_cr:,.2f} crore = AMFI rank-{cutoffs.mid_rank} market "
                          f"cap (list {cutoffs.list_date}); compared with Yahoo's CURRENT NSE market cap, "
                          f"AMFI uses a 6-month all-exchange average",
            "min_bars": SHORT_HISTORY_MIN_BARS,
        },
    }

    quotes, total = client.screen_nse()
    equities = [q for q in quotes if q.get("quoteType") == "EQUITY" and base_symbol(q)]
    by_symbol = {base_symbol(q): q for q in equities}
    counts: dict = {"screener_total_reported": total, "pulled": len(quotes),
                    "nse_equities": len(by_symbol)}

    recent, no_date, older = [], [], []
    for sym, q in by_symbol.items():
        within = listed_within(first_trade(q), today, YEARS)
        if within is None:
            no_date.append(sym)             # unknown: neither old nor new, and not added
        elif within:
            recent.append(sym)
        else:
            older.append(sym)
    counts["listed_within_5y"] = len(recent)
    counts["listed_earlier"] = len(older)
    counts["no_first_trade_date"] = len(no_date)

    # Rejections too numerous to list one per line are listed as symbols under their reason.
    rejected_by_rule: dict[str, list[str]] = {"age: no first-trade date from Yahoo": sorted(no_date)}
    rejected: list[dict] = []
    sized, no_cap, small = [], [], []
    for sym in recent:
        cap = by_symbol[sym].get("marketCap")
        if not isinstance(cap, (int, float)):
            no_cap.append(sym)              # mostly ETFs and suspended scrips
        elif cap >= floor_inr:
            sized.append(sym)
        else:
            small.append(sym)
    sized.sort(key=lambda s: -by_symbol[s]["marketCap"])
    rejected_by_rule["size: no market cap from Yahoo"] = sorted(no_cap)
    rejected_by_rule[f"size: below Rs {cutoffs.mid_min_cr:,.0f} crore"] = sorted(small)
    counts["no_market_cap"] = len(no_cap)
    counts["below_size_floor"] = len(small)
    counts["above_size_floor"] = len(sized)
    already = [s for s in sized if s in core]
    counts["already_in_universe"] = already

    adapter = YFinanceNSEAdapter(client=client, symbols=[
        {"symbol": s, "name": by_symbol[s].get("longName") or s, "sector": None, "isin": None}
        for s in sized if s not in core])
    accepted, checked = [], []
    for sym in sized:
        if sym in core:
            continue
        row = verify(adapter, client, sym, today, need_recent=True)
        row["market_cap_cr"] = round(by_symbol[sym]["marketCap"] / CRORE)
        row["screener_first_trade"] = first_trade(by_symbol[sym]).isoformat()
        checked.append(row)
        if row["verified"]:
            accepted.append(row)
        else:
            rejected.append({"step": "verify", **row})
    counts["verified_by_adapter"] = sum(
        1 for r in checked if not [x for x in r.get("reasons", []) if "SECTOR_TABLE" not in x])
    counts["sector_mapped"] = sum(1 for r in checked if r["sector"] is not None)
    counts["accepted"] = len(accepted)
    # ---- established companies, for the NEW sectors only --------------------------------------
    # Same size floor and adapter check, no age rule. Yahoo's industry is read for every older
    # company above the floor; only those the table (or OWNER_SECTOR) files under a NEW sector
    # are verified, so nothing else in the universe changes by this step.
    established, est_checked = [], 0
    for sym in sorted((s for s in older if s not in core
                       and isinstance(by_symbol[s].get("marketCap"), (int, float))
                       and by_symbol[s]["marketCap"] >= floor_inr),
                      key=lambda s: -by_symbol[s]["marketCap"]):
        est_checked += 1
        industry = (client.info(f"{sym}.NS") or {}).get("industry")
        if map_sector(industry, sym) not in NEW_SECTORS:
            continue
        row = verify(YFinanceNSEAdapter(client=client, symbols=[
            {"symbol": sym, "name": by_symbol[sym].get("longName") or sym, "sector": None,
             "isin": None}]), client, sym, today, need_recent=False)
        row["market_cap_cr"] = round(by_symbol[sym]["marketCap"] / CRORE)
        row["screener_first_trade"] = str(first_trade(by_symbol[sym]))
        (established if row["verified"] else rejected).append(
            row if row["verified"] else {"step": "verify (established)", **row})
    counts["established_above_floor_checked"] = est_checked
    counts["established_accepted_into_new_sectors"] = len(established)
    out["counts"] = counts
    out["accepted"] = accepted
    out["established_accepted"] = established
    out["rejected"] = rejected
    out["rejected_by_rule"] = rejected_by_rule

    # ---- unservable _CORE symbols, and their successors ---------------------------------------
    core_adapter = YFinanceNSEAdapter(client=client)
    core_adapter.prefetch_history(list(core), HISTORY_DAYS)
    unservable = [s for s in core if len(core_adapter.history(s, HISTORY_DAYS)) == 0]
    successors = []
    for sym in unservable:
        name, sector = core[sym]
        key = name_key(name)
        pool = [q for s, q in by_symbol.items() if s not in core]
        by_prev = [q for q in pool if q.get("prevName") and name_key(q["prevName"]) == key]
        by_name = [q for q in pool if name_key(q.get("longName")) == key]
        tier, hits = ("previous name", by_prev) if len(by_prev) == 1 else ("current name", by_name)
        entry = {"symbol": sym, "universe_name": name, "universe_sector": sector, "name_key": key,
                 "matches_by_previous_name": [base_symbol(q) for q in by_prev],
                 "matches_by_current_name": [base_symbol(q) for q in by_name]}
        if len(hits) != 1:
            entry["result"] = "no unique successor in the data; not replaced"
        else:
            q = hits[0]
            succ = base_symbol(q)
            check = verify(YFinanceNSEAdapter(client=client, symbols=[
                {"symbol": succ, "name": q.get("longName"), "sector": sector, "isin": None}]),
                client, succ, today, need_recent=False)
            check.update({"matched_on": tier, "yahoo_long_name": q.get("longName"),
                          "yahoo_prev_name": q.get("prevName")})
            entry["successor"] = check
            if not check["verified"]:
                entry["result"] = "successor found but failed verification; not replaced"
            elif check["sector"] != sector:
                entry["result"] = (f"successor maps to {check['sector']}, universe says {sector}; "
                                   f"not replaced")
            else:
                entry["result"] = "replace"
        successors.append(entry)
    out["unservable_core"] = successors

    out["core_tuples"] = [[r["symbol"], r["name"], r["sector"]] for r in accepted + established]
    out["core_replacements"] = {e["symbol"]: [e["successor"]["symbol"], e["successor"]["name"],
                                              e["successor"]["sector"]]
                                for e in successors if e["result"] == "replace"}

    import yfinance.screener.query as yq  # noqa: PLC0415
    known = {norm(i) for group in yq.EQUITY_SCREENER_EQ_MAP["industry"].values() for i in group}
    out["sector_table_keys_unknown_to_yfinance"] = sorted(k for k in INDUSTRY_TO_SECTOR if k not in known)

    if check_core:
        agree, differ, unmapped = 0, [], []
        for sym, (_name, sector) in core.items():
            if sym in unservable:
                continue
            industry = (client.info(f"{sym}.NS") or {}).get("industry")
            mapped = map_sector(industry, sym)
            if mapped is None:
                unmapped.append({"symbol": sym, "universe": sector, "yahoo_industry": industry})
            elif mapped == sector:
                agree += 1
            else:
                differ.append({"symbol": sym, "universe": sector, "table": mapped,
                               "yahoo_industry": industry})
        out["core_calibration"] = {
            "note": "the fixed table applied to the hand-built _CORE sectors; a check of the table, "
                    "not a change to _CORE",
            "agree": agree, "differ": differ, "unmapped": unmapped}
    out["yahoo_calls"] = client.calls
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check-core", action="store_true",
                        help="also apply the sector table to every _CORE name and report agreement")
    print(json.dumps(main(parser.parse_args().check_core), indent=2, default=str))
