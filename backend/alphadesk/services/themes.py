"""Query-driven universe selection.

The product decides what you look at. This lets you decide — "chemical
companies with low debt", "high growth pharma under 30 PE" — and then runs the
*same* deterministic funnel over the names your query selected.

**The division of labour is the whole design.** A free-text query is a language
problem, so it is parsed into a structured intent. Everything after that is
arithmetic: the intent selects symbols, and the existing screen-rank-analyse
pipeline ranks them exactly as it ranks anything else. The parser never scores
a stock and never orders a list.

That matters because the obvious implementation — hand the query to a model and
ask for ten tickers — fails in a specific and dangerous way. It returns
plausible symbols that do not exist, or that were delisted, and a recommendation
for a stock nobody can buy is worse than no recommendation. Every symbol here
comes from the real universe; the parser can only ever *filter* it.

Three honest limits, enforced rather than documented:

- A theme with too few names cannot be ranked cross-sectionally. Ten out of
  twelve is not a selection, and calling it a Top 10 would overstate the work.
- Factor z-scores are computed within the theme, not against the market. A
  sector-neutral score is meaningless when every candidate shares a sector.
- A constraint nobody can satisfy returns nothing, and says which constraint
  emptied the list, rather than quietly relaxing it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# Below this, a cross-sectional ranking is not a ranking. The z-scores that
# drive the factor model need a distribution to be scored against; with eight
# names the "distribution" is the eight names.
MIN_THEME_SIZE = 15

# Below this the request is refused outright rather than ranked badly.
ABSOLUTE_MIN = 5


# ===========================================================================
# what a query can ask for
# ===========================================================================

# Theme keywords mapped to the sectors this universe actually has. Curated
# rather than inferred: "chemicals" has no sector here, and silently returning
# an unrelated sector would be worse than saying so.
THEME_SECTORS: dict[str, list[str]] = {
    # Banking and financials are separate sectors here, and a query for
    # "financial" plausibly means either.
    "bank": ["Banking"], "banking": ["Banking"], "lender": ["Banking"],
    "financial": ["Banking", "Financials"], "financials": ["Banking", "Financials"],
    "finance": ["Banking", "Financials"], "nbfc": ["Financials"],
    "insurance": ["Financials"], "broker": ["Financials"],

    "it": ["IT"], "tech": ["IT"], "technology": ["IT"], "software": ["IT"],

    # Pharma is drug makers; hospitals, diagnostics and devices are Healthcare Services. A bare
    # "healthcare" plausibly means either, as "financial" does above.
    "pharma": ["Pharma"], "pharmaceutical": ["Pharma"], "drug": ["Pharma"], "medicine": ["Pharma"],
    "healthcare": ["Pharma", "Healthcare Services"], "health": ["Pharma", "Healthcare Services"],
    "healthcare services": ["Healthcare Services"], "hospital": ["Healthcare Services"],
    "hospitals": ["Healthcare Services"], "diagnostic": ["Healthcare Services"],
    "diagnostics": ["Healthcare Services"], "pathology": ["Healthcare Services"],
    "medical device": ["Healthcare Services"], "medical devices": ["Healthcare Services"],
    "medtech": ["Healthcare Services"],

    # "tech" stays IT (services and software); the platforms have their own words.
    "internet": ["Internet & Consumer Tech"], "consumer tech": ["Internet & Consumer Tech"],
    "consumer internet": ["Internet & Consumer Tech"], "new age tech": ["Internet & Consumer Tech"],
    "new-age tech": ["Internet & Consumer Tech"], "e-commerce": ["Internet & Consumer Tech"],
    "ecommerce": ["Internet & Consumer Tech"], "fintech": ["Internet & Consumer Tech"],
    "quick commerce": ["Internet & Consumer Tech"], "food delivery": ["Internet & Consumer Tech"],

    "auto": ["Auto"], "automobile": ["Auto"], "car": ["Auto"],
    "vehicle": ["Auto"], "motor": ["Auto"],

    # Energy and Power are distinct sectors. Folding "power" into Energy - as
    # this map did - silently answered a utilities question with oil companies.
    "energy": ["Energy"], "oil": ["Energy"], "gas": ["Energy"],
    "petroleum": ["Energy"], "refinery": ["Energy"],
    "power": ["Power"], "utility": ["Power"], "utilities": ["Power"],
    "electricity": ["Power"],

    "chemical": ["Chemicals"], "chemicals": ["Chemicals"],
    "speciality chemical": ["Chemicals"], "specialty chemical": ["Chemicals"],
    "fertiliser": ["Chemicals"], "fertilizer": ["Chemicals"],
    "paint": ["Chemicals"], "adhesive": ["Chemicals"],

    "fmcg": ["FMCG"], "consumer staples": ["FMCG"], "staples": ["FMCG"],
    "consumer durable": ["Consumer Durables"],
    "consumer durables": ["Consumer Durables"], "durables": ["Consumer Durables"],
    "appliance": ["Consumer Durables"], "electronics": ["Consumer Durables"],
    "consumer": ["FMCG", "Consumer Durables"],

    "metal": ["Metals"], "metals": ["Metals"], "steel": ["Metals"],
    "mining": ["Metals"], "aluminium": ["Metals"], "aluminum": ["Metals"],

    "capital goods": ["Capital Goods"], "engineering": ["Capital Goods"],
    "machinery": ["Capital Goods"], "industrial": ["Capital Goods"],
    "defence": ["Capital Goods"], "defense": ["Capital Goods"],

    "infra": ["Infra"], "infrastructure": ["Infra"], "construction": ["Infra"],
    "cement": ["Infra"], "road": ["Infra"],

    "telecom": ["Telecom"], "telecommunication": ["Telecom"],
    "realty": ["Realty"], "property": ["Realty"], "real estate": ["Realty"],
    "housing": ["Realty"],
}

# Numeric constraints the parser understands, and the fundamental each reads.
# `lower_is_better` decides which way a bare "low"/"high" points.
CONSTRAINTS: dict[str, dict] = {
    "pe": {"field": "pe", "lower_is_better": True,
           "words": ["pe", "p/e", "price to earnings", "valuation", "cheap", "expensive"]},
    "debt": {"field": "debt_equity", "lower_is_better": True,
             "words": ["debt", "leverage", "borrowing", "debt to equity", "debt/equity"]},
    "growth": {"field": "rev_growth_yoy", "lower_is_better": False,
               "words": ["growth", "growing", "revenue growth", "topline"]},
    "profit_growth": {"field": "profit_growth_yoy", "lower_is_better": False,
                      "words": ["profit growth", "earnings growth", "bottomline"]},
    "roce": {"field": "roce", "lower_is_better": False,
             "words": ["roce", "roe", "return on capital", "quality", "profitable",
                       "profitability"]},
    "pledge": {"field": "promoter_pledge", "lower_is_better": True,
               "words": ["pledge", "pledged", "promoter pledge"]},
    # "small companies" is one of the most natural things to ask for, and it
    # was unanswerable: market cap was in the statements and never surfaced as
    # something a query could filter on.
    "size": {"field": "market_cap", "lower_is_better": False,
             "words": ["market cap", "marketcap", "mcap", "size", "smallcap",
                       "small cap", "midcap", "mid cap", "largecap",
                       "large cap",
                       # "small" alone cannot go here - "small debt" would
                       # then filter on market cap. Paired with a company
                       # noun it is unambiguous.
                       "small company", "small companies", "small firm", "small firms", "small stock", "small stocks", "small cap", "small caps", "small tier", "small tiers", "small-tier", "tiny company", "tiny companies", "tiny firm", "tiny firms", "tiny stock", "tiny stocks", "tiny cap", "tiny caps", "tiny tier", "tiny tiers", "micro company", "micro companies", "micro firm", "micro firms", "micro stock", "micro stocks", "micro cap", "micro caps", "micro tier", "micro tiers", "mid company", "mid companies", "mid firm", "mid firms", "mid stock", "mid stocks", "mid cap", "mid caps", "mid tier", "mid tiers", "mid-tier", "midtier", "middle tier", "middle tiers", "medium company", "medium companies", "medium firm", "medium firms", "medium stock", "medium stocks", "medium cap", "medium caps", "medium tier", "medium tiers", "large company", "large companies", "large firm", "large firms", "large stock", "large stocks", "large cap", "large caps", "large tier", "large tiers", "large-tier", "big company", "big companies", "big firm", "big firms", "big stock", "big stocks", "big cap", "big caps", "big tier", "big tiers", "huge company", "huge companies", "huge firm", "huge firms", "huge stock", "huge stocks", "huge cap", "huge caps", "huge tier", "huge tiers", "mega company", "mega companies", "mega firm", "mega firms", "mega stock", "mega stocks", "mega cap", "mega caps", "mega tier", "mega tiers", "top tier", "top tiers", "top-tier"]},
    # "under 500 rupees" - the last close. Only ever with the user's own number (see parse_query):
    # "low price" alone is not a threshold, and inventing one would be a number the system made up.
    # Bare "price" is not a word here: it is inside "price to earnings".
    "price": {"field": "price", "lower_is_better": True, "needs_number": True,
              "words": ["rupees", "rupee", "priced", "share price", "stock price"]},
    # "best performing" - measured, not asserted. Trailing return over the
    # window the rest of the system uses.
    "performance": {"field": "return_6m", "lower_is_better": False,
                    "words": ["performance", "performing", "performer", "return",
                              "returns", "gainer", "gainers", "momentum", "rally"]},
}

# Words that pin a size query even without "small"/"large" beside them.
SIZE_WORDS: dict[str, str] = {
    "smallcap": "<=", "small cap": "<=",
    "midcap": "<=", "mid cap": "<=",
    "largecap": ">=", "large cap": ">=",
    "small company": "<=",
    "small companies": "<=",
    "small firm": "<=",
    "small firms": "<=",
    "small stock": "<=",
    "small stocks": "<=",
    "small caps": "<=",
    "small tier": "<=",
    "small tiers": "<=",
    "small-tier": "<=",
    "tiny company": "<=",
    "tiny companies": "<=",
    "tiny firm": "<=",
    "tiny firms": "<=",
    "tiny stock": "<=",
    "tiny stocks": "<=",
    "tiny cap": "<=",
    "tiny caps": "<=",
    "tiny tier": "<=",
    "tiny tiers": "<=",
    "micro company": "<=",
    "micro companies": "<=",
    "micro firm": "<=",
    "micro firms": "<=",
    "micro stock": "<=",
    "micro stocks": "<=",
    "micro cap": "<=",
    "micro caps": "<=",
    "micro tier": "<=",
    "micro tiers": "<=",
    "mid company": "<=",
    "mid companies": "<=",
    "mid firm": "<=",
    "mid firms": "<=",
    "mid stock": "<=",
    "mid stocks": "<=",
    "mid caps": "<=",
    "mid tier": "<=",
    "mid tiers": "<=",
    "mid-tier": "<=",
    "midtier": "<=",
    "middle tier": "<=",
    "middle tiers": "<=",
    "medium company": "<=",
    "medium companies": "<=",
    "medium firm": "<=",
    "medium firms": "<=",
    "medium stock": "<=",
    "medium stocks": "<=",
    "medium cap": "<=",
    "medium caps": "<=",
    "medium tier": "<=",
    "medium tiers": "<=",
    "large company": ">=",
    "large companies": ">=",
    "large firm": ">=",
    "large firms": ">=",
    "large stock": ">=",
    "large stocks": ">=",
    "large caps": ">=",
    "large tier": ">=",
    "large tiers": ">=",
    "large-tier": ">=",
    "big company": ">=",
    "big companies": ">=",
    "big firm": ">=",
    "big firms": ">=",
    "big stock": ">=",
    "big stocks": ">=",
    "big cap": ">=",
    "big caps": ">=",
    "big tier": ">=",
    "big tiers": ">=",
    "huge company": ">=",
    "huge companies": ">=",
    "huge firm": ">=",
    "huge firms": ">=",
    "huge stock": ">=",
    "huge stocks": ">=",
    "huge cap": ">=",
    "huge caps": ">=",
    "huge tier": ">=",
    "huge tiers": ">=",
    "mega company": ">=",
    "mega companies": ">=",
    "mega firm": ">=",
    "mega firms": ">=",
    "mega stock": ">=",
    "mega stocks": ">=",
    "mega cap": ">=",
    "mega caps": ">=",
    "mega tier": ">=",
    "mega tiers": ">=",
    "top tier": ">=",
    "top tiers": ">=",
    "top-tier": ">=",
}

LOW_WORDS = {"low", "lower", "small", "minimal", "little", "less", "cheap", "under", "below"}
HIGH_WORDS = {"high", "higher", "strong", "large", "good", "big", "above", "over", "best"}
NEGATIONS = {"no", "not", "without", "zero", "free", "avoid", "exclude"}


@dataclass
class Constraint:
    field: str
    operator: str        # "<=" or ">="
    value: float | None  # None = relative ("low debt" with no number)
    source: str          # the words that produced it

    def describe(self) -> str:
        if self.value is None:
            direction = "lowest" if self.operator == "<=" else "highest"
            return f"{direction} {self.field.replace('_', ' ')}"
        symbol = "≤" if self.operator == "<=" else "≥"
        return f"{self.field.replace('_', ' ')} {symbol} {self.value:g}"


@dataclass
class QueryIntent:
    query: str
    sectors: list[str] = field(default_factory=list)
    # Companies the query NAMED, as symbols: a full company name (two or more whole words) or an
    # exact ticker. This is the only way a word becomes a name filter (see `company_matches`).
    names: list[str] = field(default_factory=list)
    name_labels: list[str] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    # Words the parser did not understand. Reported, never used as a filter: leftover words used
    # to become name filters, and "invest" selected Cholamandalam Investment and Finance.
    unmatched: list[str] = field(default_factory=list)
    ignored: list[dict] = field(default_factory=list)      # [{"text", "why"}]

    @property
    def is_empty(self) -> bool:
        return not (self.sectors or self.names or self.constraints)

    def describe(self) -> str:
        parts = []
        if self.sectors:
            parts.append(f"sector: {', '.join(self.sectors)}")
        if self.names:
            parts.append(f"company: {', '.join(self.name_labels or self.names)}")
        for constraint in self.constraints:
            parts.append(constraint.describe())
        return " · ".join(parts) if parts else "no filter understood"

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "sectors": self.sectors,
            "names": self.names,
            "name_labels": self.name_labels,
            "ignored": self.ignored,
            "constraints": [
                {"field": c.field, "operator": c.operator, "value": c.value,
                 "source": c.source, "describe": c.describe()}
                for c in self.constraints
            ],
            "unmatched_terms": self.unmatched,
            "summary": self.describe(),
        }


# ===========================================================================
# parsing
# ===========================================================================

_NUMBER = re.compile(r"(\d+(?:\.\d+)?)")


def _number_owners(text: str, positions: dict[str, tuple[int, int]]) -> dict[str, float]:
    """Assign each number in the query to the constraint word nearest to it.

    "high growth IT under 30 PE" holds one number and two constraints. Any
    window-based rule gets this wrong in one direction or the other: too narrow
    and "PE below 25" loses its number, too wide and the 30 silently becomes
    "revenue growth >= 30%" as well — a far narrower request than was typed,
    and the user is never told.

    Nearest-wins is the rule people actually mean. "30" sits one character from
    "PE" and eight from "growth", so it belongs to PE.
    """
    owners: dict[str, float] = {}

    for match in _NUMBER.finditer(text):
        # "top 10" is a count, never a threshold: skip it here, or it claims the constraint word
        # nearest to it and the real number ("under 500 rupees") is never considered.
        if re.search(r"\btop\s*$", text[: match.start()]):
            continue
        centre = (match.start() + match.end()) / 2
        nearest, best = None, float("inf")

        for name, (start, end) in positions.items():
            distance = min(abs(centre - start), abs(centre - end))
            if distance < best:
                nearest, best = name, distance

        # A number with no constraint anywhere near it is not a threshold —
        # "top 10 pharma" must not become "PE <= 10".
        if nearest is not None and best <= 20 and nearest not in owners:
            owners[nearest] = float(match.group(1))

    return owners


def _direction(name: str, word: str, spec: dict, before: str, context: str) -> str:
    """Which way this constraint points.

    In precedence order, because these genuinely disagree:

    1. A word that names a size band. "midcap" already says
       small-to-middling, so reading the surrounding text for a low/high
       hint can only contradict what the word itself stated.
    2. An explicit low/high nearby, or a negation, which reads as low.
    3. The obviously desirable direction. "high PE" is nobody's request, so
       a bare mention of PE means cheap.

    The word boundaries matter: without them "no" matches inside "another"
    and "over" inside "overall", and the direction becomes a lottery.
    """
    if name == "size" and word in SIZE_WORDS:
        return SIZE_WORDS[word]

    def mentions(words, haystack: str) -> bool:
        return any(
            re.search(rf"\b{re.escape(w)}\b", haystack) for w in words
        )

    negated = mentions(NEGATIONS, before)
    wants_low = negated or mentions(LOW_WORDS, context)
    wants_high = mentions(HIGH_WORDS, context)

    if wants_low and not wants_high:
        return "<="
    if wants_high and not wants_low:
        return ">="
    return "<=" if spec["lower_is_better"] else ">="


# Words that ask for a ranking or are filler. They are reported as ignored ("a ranking word") and
# can never select a company - "best" is in "Best Agrolife" and "invest" is in "Cholamandalam
# Investment", and neither says anything about which stocks the user wants.
RANKING_WORDS = frozenset({
    "best", "top", "good", "great", "strong", "nice", "better", "greatest", "leading",
    "invest", "investing", "investment", "investments", "investor", "investors", "buy", "buying",
    "stock", "stocks", "share", "shares", "company", "companies", "firm", "firms", "business",
    "businesses", "name", "names", "pick", "picks", "list", "ideas", "idea", "recommend",
    "recommended", "worth", "opportunity", "opportunities", "new", "age", "newage",
})

# Function words and connectives: silent, they carry no request at all.
FUNCTION_WORDS = frozenset({
    "the", "and", "for", "with", "that", "have", "has", "are", "was", "want", "you", "your",
    "who", "what", "which", "any", "all", "can", "will", "not", "but", "from", "into", "than",
    "then", "this", "these", "those", "some", "give", "show", "find", "tell", "please", "about",
    "which", "where", "when", "how", "out", "get", "got", "too", "very", "more", "most", "less",
    "like", "such", "also", "just", "only", "own", "over", "under", "below", "above",
})   # NOT "long"/"short"/"term"/"today": a horizon word we cannot honour must be reported

_LEGAL_SUFFIXES = frozenset({"ltd", "limited", "inc", "corp", "corporation", "co", "pvt", "private", "plc"})


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def company_matches(text: str, universe: list[dict]) -> list[dict]:
    """Companies the text NAMES: a full name (two or more whole words) or an exact ticker.

    Deliberately narrow. A name matches only when all of its words, in order, appear as whole
    words in the query; a single word ("tata", "invest") is never a company. A ticker matches
    only as a whole token of three or more letters that is not a ranking or function word.
    """
    words = _words(text)
    padded = " " + " ".join(words) + " "
    generic = RANKING_WORDS | FUNCTION_WORDS
    found: list[dict] = []
    for row in universe:
        name_words = _words(row.get("name", ""))
        while name_words and name_words[-1] in _LEGAL_SUFFIXES:
            name_words.pop()
        by_name = len(name_words) >= 2 and (" " + " ".join(name_words) + " ") in padded
        symbol = row["symbol"].lower()
        by_ticker = len(symbol) >= 3 and symbol not in generic and symbol in words
        if by_name or by_ticker:
            found.append(row)
    return found


def strip_company_phrases(text: str, matches: list[dict]) -> str:
    """Remove the words that named a company, so 'Tata Chemicals' is not ALSO a chemicals filter."""
    out = " " + (text or "").lower() + " "
    for row in matches:
        name_words = _words(row.get("name", ""))
        while name_words and name_words[-1] in _LEGAL_SUFFIXES:
            name_words.pop()
        if len(name_words) >= 2:
            out = re.sub(r"(?<![a-z0-9])" + r"[^a-z0-9]+".join(map(re.escape, name_words))
                         + r"(?![a-z0-9])", " ", out)
        out = re.sub(r"(?<![a-z0-9])" + re.escape(row["symbol"].lower()) + r"(?![a-z0-9])", " ", out)
    return out


def parse_query(query: str) -> QueryIntent:
    """Turn free text into a structured filter.

    Deterministic on purpose. Everything it can understand, it understands the
    same way every time; everything it cannot, it reports as unmatched rather
    than guessing. A parser that silently drops half a query is worse than one
    that says which half it ignored — the user can then rephrase.
    """
    intent = QueryIntent(query=query)
    text = (query or "").lower().strip()
    if not text:
        return intent
    # "₹500", "rs 500", "rs.500" -> "rupees 500": one spelling for the price constraint to find.
    text = re.sub(r"₹\s*", " rupees ", text)
    text = re.sub(r"(?<![a-z])rs\.?\s*(?=\d)", " rupees ", text)

    consumed: set[str] = set()

    # ---- sectors, longest phrase first, and a matched phrase is blanked so its words cannot match
    # again: "consumer tech" must not also read as "consumer" (FMCG, durables) and "tech" (IT), nor
    # "healthcare services" as "healthcare" (which adds Pharma), nor "new-age tech" as "tech".
    sector_text = text
    for phrase in sorted(THEME_SECTORS, key=len, reverse=True):
        pattern = rf"\b{re.escape(phrase)}\b"
        if re.search(pattern, sector_text):
            for sector in THEME_SECTORS[phrase]:
                if sector not in intent.sectors:
                    intent.sectors.append(sector)
            consumed.update(phrase.split())
            sector_text = re.sub(pattern, " ", sector_text)

    # ---- locate every constraint word first, so a number can be given to the
    # one it is nearest to rather than to whichever happens to be checked first
    positions: dict[str, tuple[int, int]] = {}
    found_words: dict[str, str] = {}
    for name, spec in CONSTRAINTS.items():
        for word in sorted(spec["words"], key=len, reverse=True):
            match = re.search(rf"\b{re.escape(word)}\b", text)
            if match:
                positions[name] = (match.start(), match.end())
                found_words[name] = word
                break

    numbers = _number_owners(text, positions)

    for name, (start, end) in positions.items():
        spec = CONSTRAINTS[name]
        word = found_words[name]

        before = text[max(0, start - 25) : start]
        after = text[end : end + 25]
        context = f"{before} {after}"

        operator = _direction(name, word, spec, before, context)

        value = numbers.get(name)
        # A count, not a threshold: "top 10 pharma" must not become "PE <= 10".
        if value is not None and re.search(rf"\btop\s+{value:g}\b", text):
            value = None

        consumed.update(word.split())
        if spec.get("needs_number") and value is None:
            intent.ignored.append({"text": word, "why": f"a {name} filter needs a number, "
                                                        "e.g. 'under 500 rupees'"})
            continue
        intent.constraints.append(
            Constraint(spec["field"], operator, value, source=word)
        )

    # ---- leftover words are REPORTED, never used as filters
    silent = FUNCTION_WORDS | consumed | NEGATIONS
    direction = LOW_WORDS | HIGH_WORDS
    for word in re.findall(r"[a-z]{3,}", text):
        if word in silent or word in intent.unmatched:
            continue
        if word in direction and intent.constraints and word not in RANKING_WORDS:
            continue          # steering a measure ("low debt"), not left over
        if word in RANKING_WORDS and word in direction and intent.constraints:
            continue          # "best growth": 'best' steered the measure it sits beside
        intent.unmatched.append(word)
        why = ("a ranking word, not a filter" if word in RANKING_WORDS
               else "not something this universe can be filtered by")
        intent.ignored.append({"text": word, "why": why})

    return intent


# ===========================================================================
# resolution
# ===========================================================================


@dataclass
class Resolution:
    intent: QueryIntent
    symbols: list[str] = field(default_factory=list)
    rankable: bool = False
    reason: str = ""
    dropped: dict[str, int] = field(default_factory=dict)
    #: Which measure `symbols` is sorted by, so the caller can say so rather
    #: than leaving the reader to guess whether the order means anything.
    ordered_by: str | None = None
    #: Names a numeric filter could not be checked on because the value is unknown. Never in
    #: `symbols` (they did not pass anything) and never silently dropped (they did not fail).
    unchecked: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "intent": self.intent.to_dict(),
            "symbols": self.symbols,
            "unchecked": self.unchecked,
            "count": len(self.symbols),
            "rankable": self.rankable,
            "reason": self.reason,
            "excluded_by": self.dropped,
            "ordered_by": self.ordered_by,
        }


def resolve(
    intent: QueryIntent,
    universe: list[dict],
    fundamentals: dict[str, dict] | None = None,
    relative_share: float = 0.5,
) -> Resolution:
    """Select the symbols a query asks for, from the real universe only.

    A relative constraint ("low debt", no number) keeps the better half rather
    than applying an invented threshold: there is no defensible absolute value
    for "low", and picking one would be a number the system made up.
    """
    fundamentals = fundamentals or {}
    result = Resolution(intent=intent)

    if intent.is_empty:
        result.reason = (
            "Nothing in that query matched a sector, a company name or a "
            "financial constraint. Try naming a sector, or a measure such as "
            "debt, growth, PE or ROCE."
        )
        return result

    rows = list(universe)
    dropped: dict[str, int] = {}
    unmeasured: str | None = None
    unchecked: list[dict] = []

    # ---- sector
    if intent.sectors:
        before = len(rows)
        rows = [r for r in rows if r.get("sector") in intent.sectors]
        dropped["sector"] = before - len(rows)

    # ---- companies the query named (full name or exact ticker; AND with everything else)
    if intent.names:
        before = len(rows)
        wanted = set(intent.names)
        rows = [r for r in rows if r["symbol"] in wanted]
        dropped["name"] = before - len(rows)

    # ---- numeric constraints
    for constraint in intent.constraints:
        values = {
            r["symbol"]: fundamentals.get(r["symbol"], {}).get(constraint.field)
            for r in rows
        }
        usable = {s: v for s, v in values.items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool)}
        # A name without this measure cannot be said to pass it. It leaves the main list for its
        # own labelled section, under the first filter it could not be checked on.
        for r in rows:
            if r["symbol"] not in usable:
                unchecked.append({"symbol": r["symbol"], "field": constraint.field,
                                  "constraint": constraint.describe(),
                                  "reason": f"could not check: {constraint.field.replace('_', ' ')} unknown"})
        if not usable:
            # Nobody has this measure. Skipping the constraint would let every remaining company
            # through as if it had passed: a data outage presented as an answer. Empty, and say why.
            dropped[constraint.describe()] = len(rows)
            unmeasured = constraint.describe()
            rows = []
            break

        before = len(rows)

        if constraint.value is not None:
            keep = {
                s for s, v in usable.items()
                if (v <= constraint.value if constraint.operator == "<=" else v >= constraint.value)
            }
        else:
            # Relative: keep the better half on this measure.
            ordered = sorted(
                usable.items(), key=lambda kv: kv[1],
                reverse=constraint.operator == ">=",
            )
            cutoff = max(ABSOLUTE_MIN, int(len(ordered) * relative_share))
            keep = {s for s, _ in ordered[:cutoff]}

        rows = [r for r in rows if r["symbol"] in keep]
        removed = before - len(rows)
        if removed:
            dropped[constraint.describe()] = removed

    # Order by what was actually asked for, not by universe order.
    #
    # Presentation only - it changes nothing about which names were selected,
    # and the funnel re-ranks them from scratch. But a "small companies" result
    # whose visible list opens with RELIANCE and BHARTIARTL reads as a broken
    # filter even when the filter is correct, and a result nobody believes is
    # no more use than a wrong one.
    ordering = next(
        (
            c
            for c in intent.constraints
            if any(
                isinstance(fundamentals.get(r["symbol"], {}).get(c.field), (int, float))
                for r in rows
            )
        ),
        None,
    )
    if ordering is not None:
        descending = ordering.operator == ">="

        def _sort_key(row: dict) -> tuple[int, float]:
            value = fundamentals.get(row["symbol"], {}).get(ordering.field)
            if not isinstance(value, (int, float)):
                # Unmeasured goes last in either direction. It is not a zero and
                # it is not a best score.
                return (1, 0.0)
            return (0, -float(value) if descending else float(value))

        rows = sorted(rows, key=_sort_key)

    result.symbols = [r["symbol"] for r in rows]
    result.unchecked = unchecked
    result.ordered_by = ordering.describe() if ordering is not None else None
    result.dropped = dropped

    if not result.symbols and unmeasured is not None:
        result.reason = (
            f"No covered company has a measured value for '{unmeasured}', so it cannot be applied "
            "- and it is not skipped, because skipping would list every company as a match."
        )
        return result

    if not result.symbols:
        emptied = max(dropped, key=dropped.get) if dropped else "the filters"
        result.reason = (
            f"No stock in the universe satisfies that query. The filter that "
            f"removed the most was {emptied}. Loosening it would help — the "
            "constraints are applied as written rather than quietly relaxed."
        )
        return result

    if len(result.symbols) < ABSOLUTE_MIN:
        result.reason = (
            f"Only {len(result.symbols)} stock(s) match. That is too few to "
            "screen, rank or compare — they are listed, not ranked."
        )
        return result

    if len(result.symbols) < MIN_THEME_SIZE:
        result.rankable = False
        result.reason = (
            f"{len(result.symbols)} stocks match, below the {MIN_THEME_SIZE} "
            "needed for a cross-sectional ranking. Ten out of twelve is not a "
            "selection, so these are shown in order without being presented as "
            "a Top 10."
        )
        return result

    result.rankable = True
    result.reason = f"{len(result.symbols)} stocks match: {intent.describe()}."
    return result


def understand(
    query: str, universe: list[dict], fundamentals: dict[str, dict] | None = None
) -> Resolution:
    """Parse and resolve in one call."""
    named = company_matches(query, universe)
    intent = parse_query(strip_company_phrases(query, named))
    intent.query = query
    intent.names = [r["symbol"] for r in named]
    intent.name_labels = [r["name"] for r in named]
    return resolve(intent, universe, fundamentals)
