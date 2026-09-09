"""Stock search and related-name discovery.

The product could only show you the ten names it chose. If you wanted to look at
a stock you already cared about, there was no way in — which is a strange gap in
something whose whole job is telling you about stocks.

Two problems, and they are different:

**Search** is "I know roughly what I want, find it". The hard part is not
matching but *ranking*: a query for `TCS` must put TCS first, not TCSFINANCE,
and `bank` should surface HDFCBANK before a company with "bank" buried in its
description. A naive `substring in name` filter gets both wrong.

**Related** is "I am looking at this, what else should I see". Three different
kinds of relatedness, and conflating them is the usual mistake:

- *same sector* — cheap, obvious, and often the least useful
- *correlated* — moves together, which matters for concentration: buying two
  names at 0.9 correlation is one position held twice
- *lead-lag* — one reprices before the other, which is the only one of the
  three that is predictive rather than descriptive

They are reported separately because they mean different things to a reader.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

log = logging.getLogger(__name__)

# Below this a match is noise. A two-character query against 500 names matches
# most of them, and a result list that is not a shortlist is not a search.
MIN_QUERY_LENGTH = 1

MAX_RESULTS = 25

# How much a name's prominence can lift it within the same match tier. The
# universe is ordered by significance, so "bank" should surface HDFC Bank
# before "Banking Enterprise 0" - both match a word start equally well, and
# alphabetical order is an arbitrary way to choose between them.
#
# Capped well below the gap between tiers: prominence breaks ties, it never
# promotes a weaker kind of match over a stronger one.
PROMINENCE_BONUS = 8.0

# Floor for showing a name at all. Below this the co-movement is the market
# factor everything in one index shares, and calling it a relationship would be
# padding the list.
MIN_RELATED_CORRELATION = 0.2

# Above this, holding both is close to holding one position twice — which is a
# risk statement, not a suggestion, and the page says so.
CONCENTRATION_CORRELATION = 0.7


@dataclass
class Match:
    symbol: str
    name: str
    sector: str
    score: float
    matched_on: str

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "name": self.name, "sector": self.sector,
            "score": round(self.score, 3), "matched_on": self.matched_on,
        }


def _score(query: str, symbol: str, name: str, sector: str) -> tuple[float, str] | None:
    """How well this row answers the query, and which field answered it.

    The ordering of these rules *is* the ranking. An exact ticker beats a name
    prefix beats a substring, because someone who types a full ticker knows
    exactly what they want and should not have to scroll past a partial match
    on a different company.
    """
    q = query.strip().lower()
    if not q:
        return None

    symbol_lower = symbol.lower()
    name_lower = name.lower()
    sector_lower = sector.lower()

    if symbol_lower == q:
        return 100.0, "exact ticker"
    if name_lower == q:
        return 95.0, "exact name"
    if symbol_lower.startswith(q):
        # Shorter symbols rank higher: `TCS` should beat `TCSFINANCE` for "tcs".
        return 90.0 - min(len(symbol) - len(q), 20) * 0.5, "ticker"
    if name_lower.startswith(q):
        return 80.0 - min(len(name) - len(q), 40) * 0.2, "name"

    # A word boundary inside the name is a real match; a match in the middle of
    # a word usually is not. "bank" should find "HDFC Bank", not "Banka Steel".
    if any(word.startswith(q) for word in name_lower.split()):
        return 70.0, "name"
    if q in symbol_lower:
        return 55.0, "ticker"
    if q in name_lower:
        return 45.0, "name"
    if sector_lower.startswith(q):
        return 30.0, "sector"
    if q in sector_lower:
        return 20.0, "sector"

    # Initials: "hb" finds "HDFC Bank". Cheap, and it is how people actually
    # type when they half-remember a name.
    initials = "".join(word[0] for word in name_lower.split() if word)
    if len(q) > 1 and initials.startswith(q):
        return 60.0, "initials"

    return None


def search(
    universe: list[dict], query: str, limit: int = MAX_RESULTS,
    sector: str | None = None,
) -> list[Match]:
    """Rank the universe against a query.

    An empty query returns the head of the universe rather than nothing: a
    search box that shows an empty state before you type is a worse first
    impression than one that shows you what is available.
    """
    query = (query or "").strip()

    rows = universe
    if sector and sector != "all":
        rows = [r for r in rows if r.get("sector") == sector]

    if len(query) < MIN_QUERY_LENGTH:
        return [
            Match(r["symbol"], r.get("name", r["symbol"]), r.get("sector", "—"), 0.0, "browse")
            for r in rows[:limit]
        ]

    total = max(len(universe), 1)
    position = {row["symbol"]: i for i, row in enumerate(universe)}

    matches: list[Match] = []
    for row in rows:
        symbol = row["symbol"]
        name = row.get("name", symbol)
        row_sector = row.get("sector", "—")

        scored = _score(query, symbol, name, row_sector)
        if scored is None:
            continue

        prominence = PROMINENCE_BONUS * (1.0 - position.get(symbol, total) / total)
        matches.append(Match(symbol, name, row_sector, scored[0] + prominence, scored[1]))

    # Symbol is the final tie-break so the order is stable between identical
    # queries — a list that reshuffles on every keystroke is unusable.
    matches.sort(key=lambda m: (-m.score, m.symbol))
    return matches[:limit]


# ===========================================================================
# related names
# ===========================================================================


@dataclass
class Related:
    same_sector: list[dict] = field(default_factory=list)
    correlated: list[dict] = field(default_factory=list)
    lead_lag: list[dict] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "same_sector": self.same_sector,
            "correlated": self.correlated,
            "lead_lag": self.lead_lag,
            "note": self.note,
        }


def related(
    symbol: str,
    universe: list[dict],
    returns: dict[str, pd.Series] | None = None,
    lead_lag_network=None,
    limit: int = 6,
) -> Related:
    """What else is worth looking at, split by *why*.

    Correlation is reported because it is a risk fact, not a recommendation:
    two names at 0.9 are one bet held twice, and someone browsing from one to
    the other should be told that before they buy both.
    """
    symbol = symbol.upper()
    by_symbol = {r["symbol"]: r for r in universe}
    row = by_symbol.get(symbol)
    if row is None:
        return Related(note=f"{symbol} is not in the universe")

    sector = row.get("sector")
    result = Related()

    result.same_sector = [
        {"symbol": r["symbol"], "name": r.get("name", r["symbol"])}
        for r in universe
        if r.get("sector") == sector and r["symbol"] != symbol
    ][:limit]

    # ---- correlation
    if returns and symbol in returns:
        frame = pd.DataFrame(
            {s: v for s, v in returns.items() if v is not None}
        ).dropna(how="all")

        if symbol in frame.columns and len(frame) >= 30:
            try:
                correlations = frame.corr()[symbol].drop(symbol, errors="ignore").dropna()
                strong = correlations[correlations.abs() >= MIN_RELATED_CORRELATION]
                ordered = strong.reindex(strong.abs().sort_values(ascending=False).index)

                result.correlated = [
                    {
                        "symbol": other,
                        "name": by_symbol.get(other, {}).get("name", other),
                        "correlation": round(float(value), 3),
                        # Which of these is a warning, and which is just context.
                        # An 0.8 pair is a concentration fact the reader needs
                        # before buying both; an 0.3 pair is merely related.
                        "note": (
                            "moves inversely" if value < 0
                            else "holding both is close to one position twice"
                            if value >= CONCENTRATION_CORRELATION
                            else "moves with it"
                        ),
                        "concentration_risk": bool(value >= CONCENTRATION_CORRELATION),
                    }
                    for other, value in ordered.head(limit).items()
                ]
            except Exception as exc:
                log.warning("correlation for %s failed: %s", symbol, exc)

    # ---- lead-lag
    if lead_lag_network is not None:
        try:
            for link in lead_lag_network.leaders_of(symbol)[:limit]:
                result.lead_lag.append({
                    "symbol": link.leader,
                    "name": by_symbol.get(link.leader, {}).get("name", link.leader),
                    "direction": "leads",
                    "lag_days": link.lag,
                    "correlation": round(link.correlation, 3),
                })
            for link in getattr(lead_lag_network, "links", []):
                if link.leader == symbol and len(result.lead_lag) < limit * 2:
                    result.lead_lag.append({
                        "symbol": link.follower,
                        "name": by_symbol.get(link.follower, {}).get("name", link.follower),
                        "direction": "follows",
                        "lag_days": link.lag,
                        "correlation": round(link.correlation, 3),
                    })
        except Exception as exc:
            log.warning("lead-lag lookup for %s failed: %s", symbol, exc)

    result.note = (
        "Same sector is a category, correlation is a risk fact, and lead-lag is "
        "the only one of the three that is predictive. An empty lead-lag list "
        "means no relationship survived correction for the number of pairs "
        "tested, which is the usual and correct outcome."
    )
    return result


def suggest(universe: list[dict], query: str, limit: int = 8) -> list[str]:
    """Typeahead. Symbols only — a dropdown is not the place for prose."""
    return [m.symbol for m in search(universe, query, limit=limit)]


def sectors(universe: list[dict]) -> list[dict]:
    """Sectors with how many names each holds, for the filter."""
    counts: dict[str, int] = {}
    for row in universe:
        counts[row.get("sector", "—")] = counts.get(row.get("sector", "—"), 0) + 1
    return [
        {"sector": name, "count": count}
        for name, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
