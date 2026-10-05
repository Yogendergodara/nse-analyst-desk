"""NSE universe. Real large/mid-cap tickers with sectors, padded to 500 names.

In production this is loaded from the NSE scrip master plus point-in-time index
membership (spec DI-2). Held here so the platform runs offline.
"""

from __future__ import annotations

from alphadesk.domain.constants import stable_hash

SECTORS = [
    "Banking",
    "IT",
    "Energy",
    "FMCG",
    "Auto",
    "Pharma",
    "Metals",
    "Infra",
    "Financials",
    "Chemicals",
    "Realty",
    "Telecom",
    "Power",
    "Consumer Durables",
    "Capital Goods",
    # Added 2026-10-05 at the owner's request. Before, internet companies were filed under IT,
    # Financials or Pharma by whatever Yahoo industry they carried, and hospitals under Pharma.
    "Internet & Consumer Tech",
    "Healthcare Services",
]

_CORE: list[tuple[str, str, str]] = [
    ("RELIANCE", "Reliance Industries", "Energy"),
    ("TCS", "Tata Consultancy Services", "IT"),
    ("HDFCBANK", "HDFC Bank", "Banking"),
    ("ICICIBANK", "ICICI Bank", "Banking"),
    ("INFY", "Infosys", "IT"),
    ("BHARTIARTL", "Bharti Airtel", "Telecom"),
    ("SBIN", "State Bank of India", "Banking"),
    ("LT", "Larsen & Toubro", "Capital Goods"),
    ("ITC", "ITC", "FMCG"),
    ("HINDUNILVR", "Hindustan Unilever", "FMCG"),
    ("AXISBANK", "Axis Bank", "Banking"),
    ("KOTAKBANK", "Kotak Mahindra Bank", "Banking"),
    ("MARUTI", "Maruti Suzuki", "Auto"),
    ("SUNPHARMA", "Sun Pharmaceutical", "Pharma"),
    # Was TATAMOTORS, which Yahoo no longer serves (404). TMPV's previous name on Yahoo is
    # "Tata Motors Limited" and it carries the old history (first trade 1991): the same company,
    # renamed. Found and verified by scripts/find_recent_listings.py (P-7), 2026-09-30.
    ("TMPV", "Tata Motors Passenger Vehicles", "Auto"),
    ("TITAN", "Titan Company", "Consumer Durables"),
    ("ULTRACEMCO", "UltraTech Cement", "Infra"),
    ("ASIANPAINT", "Asian Paints", "Chemicals"),
    ("BAJFINANCE", "Bajaj Finance", "Financials"),
    ("WIPRO", "Wipro", "IT"),
    ("HCLTECH", "HCL Technologies", "IT"),
    ("NESTLEIND", "Nestle India", "FMCG"),
    ("POWERGRID", "Power Grid Corporation", "Power"),
    ("NTPC", "NTPC", "Power"),
    ("ONGC", "Oil & Natural Gas Corp", "Energy"),
    ("TATASTEEL", "Tata Steel", "Metals"),
    ("JSWSTEEL", "JSW Steel", "Metals"),
    ("HINDALCO", "Hindalco Industries", "Metals"),
    ("COALINDIA", "Coal India", "Energy"),
    ("ADANIENT", "Adani Enterprises", "Infra"),
    ("ADANIPORTS", "Adani Ports & SEZ", "Infra"),
    ("GRASIM", "Grasim Industries", "Chemicals"),
    ("CIPLA", "Cipla", "Pharma"),
    ("DRREDDY", "Dr Reddy's Laboratories", "Pharma"),
    ("DIVISLAB", "Divi's Laboratories", "Pharma"),
    ("EICHERMOT", "Eicher Motors", "Auto"),
    ("BAJAJ-AUTO", "Bajaj Auto", "Auto"),
    ("HEROMOTOCO", "Hero MotoCorp", "Auto"),
    ("M&M", "Mahindra & Mahindra", "Auto"),
    ("TECHM", "Tech Mahindra", "IT"),
    ("INDUSINDBK", "IndusInd Bank", "Banking"),
    ("SBILIFE", "SBI Life Insurance", "Financials"),
    ("HDFCLIFE", "HDFC Life Insurance", "Financials"),
    ("BAJAJFINSV", "Bajaj Finserv", "Financials"),
    ("BRITANNIA", "Britannia Industries", "FMCG"),
    ("TATACONSUM", "Tata Consumer Products", "FMCG"),
    ("APOLLOHOSP", "Apollo Hospitals", "Healthcare Services"),
    ("DLF", "DLF", "Realty"),
    ("GODREJPROP", "Godrej Properties", "Realty"),
    ("SIEMENS", "Siemens India", "Capital Goods"),
    ("ABB", "ABB India", "Capital Goods"),
    ("BEL", "Bharat Electronics", "Capital Goods"),
    ("HAL", "Hindustan Aeronautics", "Capital Goods"),
    ("PIDILITIND", "Pidilite Industries", "Chemicals"),
    ("SRF", "SRF", "Chemicals"),
    ("VEDL", "Vedanta", "Metals"),
    ("IOC", "Indian Oil Corporation", "Energy"),
    ("BPCL", "Bharat Petroleum", "Energy"),
    ("GAIL", "GAIL India", "Energy"),
    ("TATAPOWER", "Tata Power", "Power"),

    # Extended real-symbol coverage (GAPS §2.2, D-1): the yfinance adapter only
    # ever covers names listed here, so a themed query needing 15+ matches in
    # a narrow sector was refused far more often than it should be with just
    # the 60 above. These are well-known, actively-traded NSE names, not
    # invented ones - but unlike the 60 above they have not each been checked
    # against Yahoo's own symbol resolution at the moment this was written.
    # That is the adapter's job, not this file's: an entry that does not
    # resolve is already logged and skipped (`$X.NS: No data found`), never
    # fabricated into a price. Expect a handful to need pruning or correcting
    # over time - e.g. a corporate action changes the listed symbol - the same
    # way TATAMOTORS above already needed a look. `scripts/find_recent_listings.py` lists every
    # entry Yahoo cannot serve and looks for its successor in the data (P-7).
    ("BANKBARODA", "Bank of Baroda", "Banking"),
    ("PNB", "Punjab National Bank", "Banking"),
    ("CANBK", "Canara Bank", "Banking"),
    ("IDFCFIRSTB", "IDFC First Bank", "Banking"),
    ("FEDERALBNK", "Federal Bank", "Banking"),
    ("AUBANK", "AU Small Finance Bank", "Banking"),
    ("BANDHANBNK", "Bandhan Bank", "Banking"),

    # Yahoo does not serve LTIM (404) and no field in its data names a successor, so it stays
    # here, logged and skipped, until one is confirmed (P-7). Not replaced from memory.
    ("LTIM", "LTIMindtree", "IT"),
    ("MPHASIS", "Mphasis", "IT"),
    ("PERSISTENT", "Persistent Systems", "IT"),
    ("COFORGE", "Coforge", "IT"),
    ("LTTS", "L&T Technology Services", "IT"),
    ("OFSS", "Oracle Financial Services Software", "IT"),

    ("HINDPETRO", "Hindustan Petroleum Corporation", "Energy"),
    ("OIL", "Oil India", "Energy"),
    ("PETRONET", "Petronet LNG", "Energy"),

    ("DABUR", "Dabur India", "FMCG"),
    ("MARICO", "Marico", "FMCG"),
    ("GODREJCP", "Godrej Consumer Products", "FMCG"),
    ("COLPAL", "Colgate-Palmolive India", "FMCG"),
    ("UBL", "United Breweries", "FMCG"),
    ("VBL", "Varun Beverages", "FMCG"),

    ("TVSMOTOR", "TVS Motor Company", "Auto"),
    ("ASHOKLEY", "Ashok Leyland", "Auto"),
    ("BOSCHLTD", "Bosch Ltd", "Auto"),
    ("MRF", "MRF Ltd", "Auto"),
    ("BALKRISIND", "Balkrishna Industries", "Auto"),
    ("MOTHERSON", "Samvardhana Motherson International", "Auto"),
    ("EXIDEIND", "Exide Industries", "Auto"),

    ("LUPIN", "Lupin", "Pharma"),
    ("AUROPHARMA", "Aurobindo Pharma", "Pharma"),
    ("TORNTPHARM", "Torrent Pharmaceuticals", "Pharma"),
    ("ALKEM", "Alkem Laboratories", "Pharma"),
    ("ZYDUSLIFE", "Zydus Lifesciences", "Pharma"),
    ("BIOCON", "Biocon", "Pharma"),
    ("MANKIND", "Mankind Pharma", "Pharma"),
    ("FORTIS", "Fortis Healthcare", "Healthcare Services"),
    ("MAXHEALTH", "Max Healthcare Institute", "Healthcare Services"),
    ("LAURUSLABS", "Laurus Labs", "Pharma"),

    ("NMDC", "NMDC Ltd", "Metals"),
    ("SAIL", "Steel Authority of India", "Metals"),
    ("JINDALSTEL", "Jindal Steel & Power", "Metals"),
    ("NATIONALUM", "National Aluminium Company", "Metals"),
    ("HINDZINC", "Hindustan Zinc", "Metals"),
    ("RATNAMANI", "Ratnamani Metals & Tubes", "Metals"),

    ("SHREECEM", "Shree Cement", "Infra"),
    ("AMBUJACEM", "Ambuja Cements", "Infra"),
    ("ACC", "ACC Ltd", "Infra"),
    ("IRB", "IRB Infrastructure Developers", "Infra"),
    # Was GMRINFRA, which Yahoo no longer serves. GMRAIRPORT is the one NSE quote whose name
    # starts "GMR Airports" (previous name "GMR Infrastructure"); first trade 2006. P-7.
    ("GMRAIRPORT", "GMR Airports", "Infra"),

    ("OBEROIRLTY", "Oberoi Realty", "Realty"),
    ("PRESTIGE", "Prestige Estates Projects", "Realty"),
    ("LODHA", "Macrotech Developments", "Realty"),
    ("SOBHA", "Sobha Ltd", "Realty"),
    ("PHOENIXLTD", "Phoenix Mills", "Realty"),

    ("ICICIPRULI", "ICICI Prudential Life Insurance", "Financials"),
    ("ICICIGI", "ICICI Lombard General Insurance", "Financials"),
    ("CHOLAFIN", "Cholamandalam Investment and Finance", "Financials"),
    ("MUTHOOTFIN", "Muthoot Finance", "Financials"),
    ("PFC", "Power Finance Corporation", "Financials"),
    ("RECLTD", "REC Limited", "Financials"),
    ("LICI", "Life Insurance Corporation of India", "Financials"),
    ("SBICARD", "SBI Cards and Payment Services", "Financials"),
    ("IRFC", "Indian Railway Finance Corporation", "Financials"),
    ("SHRIRAMFIN", "Shriram Finance", "Financials"),
    ("LTF", "L&T Finance", "Financials"),
    ("SUNDARMFIN", "Sundaram Finance", "Financials"),

    ("UPL", "UPL Ltd", "Chemicals"),
    ("AARTIIND", "Aarti Industries", "Chemicals"),
    ("DEEPAKNTR", "Deepak Nitrite", "Chemicals"),
    ("NAVINFLUOR", "Navin Fluorine International", "Chemicals"),
    ("ATUL", "Atul Ltd", "Chemicals"),
    ("BERGEPAINT", "Berger Paints India", "Chemicals"),

    ("IDEA", "Vodafone Idea", "Telecom"),
    ("INDUSTOWER", "Indus Towers", "Telecom"),

    ("ADANIPOWER", "Adani Power", "Power"),
    ("ADANIGREEN", "Adani Green Energy", "Power"),
    ("NHPC", "NHPC Ltd", "Power"),
    ("SJVN", "SJVN Ltd", "Power"),
    ("TORNTPOWER", "Torrent Power", "Power"),

    ("HAVELLS", "Havells India", "Consumer Durables"),
    ("VOLTAS", "Voltas Ltd", "Consumer Durables"),
    ("CROMPTON", "Crompton Greaves Consumer Electricals", "Consumer Durables"),
    ("DIXON", "Dixon Technologies", "Consumer Durables"),
    ("WHIRLPOOL", "Whirlpool of India", "Consumer Durables"),
    ("BLUESTARCO", "Blue Star", "Consumer Durables"),

    ("CUMMINSIND", "Cummins India", "Capital Goods"),
    ("BHARATFORG", "Bharat Forge", "Capital Goods"),
    ("POLYCAB", "Polycab India", "Capital Goods"),
    ("SUPREMEIND", "Supreme Industries", "Capital Goods"),
    ("THERMAX", "Thermax Ltd", "Capital Goods"),
    ("COCHINSHIP", "Cochin Shipyard", "Capital Goods"),
    ("BEML", "BEML Ltd", "Capital Goods"),
    ("MAZDOCK", "Mazagon Dock Shipbuilders", "Capital Goods"),

    # Recent listings (P-7). Not typed from memory: every row below is the output of
    # `scripts/find_recent_listings.py` run on 2026-09-30 - an NSE quote in Yahoo's screener,
    # first traded within 5 years, market cap at least AMFI's mid-cap cut-off, at least 64 daily
    # bars through YFinanceNSEAdapter, a listing date from the adapter, Yahoo's company name, and a
    # sector from the script's fixed SECTOR_TABLE. Largest first. Re-run the script to refresh; a
    # name Yahoo's industry does not map (hotels, education, retail stores...) is left out.
    ("HYUNDAI", "Hyundai Motor India", "Auto"),
    ("VAML", "Vedanta Aluminium Metal", "Metals"),
    ("TMCV", "Tata Motors", "Auto"),
    ("ICICIAMC", "ICICI Prudential Asset Management Company", "Financials"),
    ("JIOFIN", "Jio Financial Services", "Financials"),
    ("TATACAP", "Tata Capital", "Financials"),
    ("LENSKART", "Lenskart Solutions", "Internet & Consumer Tech"),
    ("LGEINDIA", "LG Electronics India", "Consumer Durables"),
    ("ENRIN", "Siemens Energy India", "Power"),
    ("GROWW", "Billionbrains Garage Ventures", "Internet & Consumer Tech"),
    ("PAYTM", "One97 Communications", "Internet & Consumer Tech"),
    ("LLOYDSME", "Lloyds Metals and Energy", "Metals"),
    ("NTPCGREEN", "NTPC Green Energy", "Power"),
    ("BHARTIHEXA", "Bharti Hexacom", "Telecom"),
    ("BAJAJHFL", "Bajaj Housing Finance", "Financials"),
    ("WAAREEENER", "Waaree Energies", "Capital Goods"),
    ("ATHERENERG", "Ather Energy", "Auto"),
    ("HDBFS", "HDB Financial Services", "Financials"),
    ("POLICYBZR", "PB Fintech", "Internet & Consumer Tech"),
    ("PIRAMALFIN", "Piramal Finance", "Financials"),
    ("ANTHEM", "Anthem Biosciences", "Pharma"),
    ("CPPLUS", "Aditya Infotech", "Capital Goods"),
    ("AIIL", "Authum Investment & Infrastructure", "Financials"),
    ("PREMIERENE", "Premier Energies", "Capital Goods"),
    ("EMCURE", "Emcure Pharmaceuticals", "Pharma"),
    ("MEDANTA", "Global Health", "Healthcare Services"),
    ("ANANDRATHI", "Anand Rathi Wealth", "Financials"),

    # The two sectors added 2026-10-05. Output of the same script, run 2026-10-05: three recent
    # listings, then companies of any age above the same size floor that the script's table files
    # under a new sector (the hand-built list left them out only because no sector fitted them).
    # Hospitals above (Apollo, Fortis, Max, Global Health) moved from Pharma because Yahoo files
    # them under "Medical Care Facilities"; Lenskart, Groww, Paytm and PB Fintech moved to
    # Internet & Consumer Tech by the owner's classification (the script's OWNER_SECTOR).
    ("MEESHO", "Meesho", "Internet & Consumer Tech"),
    ("NYKAA", "FSN E-Commerce Ventures", "Internet & Consumer Tech"),
    ("SWIGGY", "Swiggy", "Internet & Consumer Tech"),
    ("ETERNAL", "Eternal", "Internet & Consumer Tech"),
    ("NAUKRI", "Info Edge (India)", "Internet & Consumer Tech"),
    ("ASTERDM", "Aster DM Quality Care", "Healthcare Services"),
    ("NH", "Narayana Hrudayalaya", "Healthcare Services"),
]


def _build(target: int = 500) -> list[dict]:
    out: list[dict] = [
        {"symbol": s, "name": n, "sector": sec, "isin": f"INE{stable_hash(s) % 10**9:09d}"}
        for s, n, sec in _CORE
    ]
    # Pad to a realistic universe size with synthetic mid/small caps.
    i = 0
    while len(out) < target:
        sector = SECTORS[i % len(SECTORS)]
        sym = f"NSE{i:03d}"
        out.append(
            {
                "symbol": sym,
                "name": f"{sector} Enterprise {i}",
                "sector": sector,
                "isin": f"INE{stable_hash(sym) % 10**9:09d}",
            }
        )
        i += 1
    return out


UNIVERSE: list[dict] = _build()
_BY_SYMBOL = {u["symbol"]: u for u in UNIVERSE}


def sector_of(symbol: str) -> str:
    return _BY_SYMBOL.get(symbol, {}).get("sector", "UNKNOWN")


def name_of(symbol: str) -> str:
    return _BY_SYMBOL.get(symbol, {}).get("name", symbol)
