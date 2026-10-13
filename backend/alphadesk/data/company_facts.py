"""Facts a company's own disclosure states: when it was founded, who owns it (NEXT_FIXES P-10, H14).

Same rule as the industry tags: a fact is kept only with a verbatim quote from the disclosure, stored
once and reviewable, so answering a query is a lookup and never a model call.

* **Founding year** is read by code, not a model: Yahoo's business summaries end "<Name> was
  founded in 1957 and is based in <City>." (187 of 187 on the 2026-10-13 universe). A regular
  expression over fixed wording gives the same answer every time, and the sentence it matched is
  the quote. The year must be a four-digit token inside that sentence.
* **Ownership** (`psu` / `mnc`) needs a reading - is the parent foreign, does the government own
  it or merely buy from it? - so a model reads it, and ONLY where the text contains an evidence
  phrase at all (no phrase: no call, nothing stated). Code then checks the model's quote: it is
  verbatim, it holds an evidence phrase for the class it claims, and a parent is named inside it.
  whether a named parent is foreign is still the model's reading (it must also state the parent's
  country, and a parent that is itself one of the covered NSE companies is Indian by construction).
  The first real run got 2 of 6 wrong (an Indian parent read as foreign), so the spot check is the
  control on the rest and the filter's label says "as read by the model".
* **Listing route** (IPO / demerger / migration) is not built: none of the 187 summaries states how
  the company listed, so a field that is always unknown would only look like a feature.

A fact the disclosure does not state is `None` - "not stated", never "no".
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable

from alphadesk.agents.contracts import register_prompt

log = logging.getLogger(__name__)

OWNERSHIP_CLASSES = ("psu", "mnc")
MIN_FOUNDED_YEAR = 1600          # a parse guard, not a rule about companies: older is a typo
OWNERSHIP_MAX_TOKENS = 4000      # a reasoning model thinks before it writes the JSON (see company_tags)
MIN_QUOTE_CHARS = 20

# Phrases that must appear in the quote for a class to be claimed. Fixed wording, not tickers: a
# list of PSU or MNC names from memory would be facts nobody checked.
EVIDENCE: dict[str, tuple[str, ...]] = {
    "psu": ("government of india", "central public sector", "public sector undertaking",
            "public sector enterprise", "navratna", "maharatna", "miniratna", "state-owned",
            "state owned", "government-owned", "government owned", "ministry of",
            "owned by the government"),
    "mnc": ("subsidiary of", "parent company", "majority-owned", "majority owned"),
}

OWNERSHIP_SYSTEM = """You read ONE company's own business description for who owns it.

Reply with ONE JSON object:
{"ownership": "psu" | "mnc" | null, "parent": "<parent company name, as written>" | null,
 "parent_country": "<country the parent is headquartered in>" | null,
 "quote": "<a sentence or phrase copied EXACTLY from the description that supports it>"}

- "psu": the description says the Government of India or a state government owns or controls
  THIS company. Selling to government, or listing government among its clients, is not ownership.
- "mnc": the description says THIS company is a subsidiary of (or majority owned by) a company
  whose home country is outside India; give that parent's name exactly as written and the country
  it is headquartered in. If you are not sure the parent is foreign, or the parent is an Indian
  company or an Indian business group (a promoter holding company, another Indian listed company),
  it is NOT an mnc: answer null.
- Anything else, or if you are unsure: "ownership": null and "quote": "".
Use only what the description says. A quote that is not in the description is rejected."""

register_prompt("company_ownership", OWNERSHIP_SYSTEM)


@dataclass
class CompanyFacts:
    symbol: str
    founded_year: int | None = None
    founded_year_quote: str | None = None
    ownership: str | None = None              # "psu" | "mnc" | None (= not stated)
    ownership_parent: str | None = None
    ownership_parent_country: str | None = None
    ownership_quote: str | None = None
    source: str = "business_summary"
    extracted_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


# "<Name> was founded in 1957 and is based in Mumbai, India." A sentence, so its subject is the
# company and not a subsidiary mentioned earlier. The last match wins: Yahoo ends the summary with it.
_FOUNDED = re.compile(
    r"[^.]*?\b(?:was|were)\s+(?:incorporated|founded|established)\s+in\s+(\d{4})\b[^.]*\.")


def founded_year(description: str | None, today: date | None = None) -> tuple[int, str] | None:
    """(year, the sentence it came from), or None when the text does not state one in that form."""
    if not description:
        return None
    last = None
    for match in _FOUNDED.finditer(description):
        last = match
    if last is None:
        return None
    year = int(last.group(1))
    if not MIN_FOUNDED_YEAR <= year <= (today or date.today()).year:
        return None
    return year, last.group(0).strip()


def has_ownership_evidence(description: str | None) -> bool:
    """Does the text contain any phrase an ownership claim could rest on? No: no model is asked."""
    text = _norm(description or "")
    return any(p in text for phrases in EVIDENCE.values() for p in phrases)


_COMPANY_SUFFIXES = {"limited", "ltd", "corporation", "corp", "company", "co", "inc", "plc", "pvt",
                     "private", "the"}


def _company_key(name: str) -> str:
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower().replace("&", " and ")).split()
    return " ".join(w for w in words if w not in _COMPANY_SUFFIXES)


def validate_ownership(data: Any, description: str,
                       covered_names: Iterable[str] = ()) -> tuple[dict | None, str]:
    """(accepted fields, reason). The model's claim is kept only if its quote is in the text, holds
    an evidence phrase for the class claimed, and (for an mnc) holds the parent's name, states a
    parent country other than India, and names a parent that is not itself a covered NSE company."""
    if not isinstance(data, dict):
        return None, "the reply could not be read"
    cls = data.get("ownership")
    if cls is None:
        return None, "the model found no ownership statement"
    if cls not in OWNERSHIP_CLASSES:
        return None, f"'{cls}' is not an ownership class"
    quote = str(data.get("quote") or "").strip()
    if len(quote) < MIN_QUOTE_CHARS or _norm(quote) not in _norm(description):
        return None, "the quote is not a verbatim passage of the disclosure"
    if not any(p in _norm(quote) for p in EVIDENCE[cls]):
        return None, f"the quote holds no evidence phrase for {cls}"
    parent = str(data.get("parent") or "").strip() or None
    country = str(data.get("parent_country") or "").strip() or None
    if cls == "mnc":
        if parent is None or _norm(parent) not in _norm(quote):
            return None, "an mnc needs a parent named inside the quote"
        if country is None or _norm(country) in ("india", "unknown", "indian"):
            return None, "an mnc needs a parent country other than India"
        if _company_key(parent) in {_company_key(n) for n in covered_names}:
            return None, "the parent is itself a covered Indian company"
    else:
        parent = country = None
    return {"ownership": cls, "ownership_parent": parent, "ownership_parent_country": country,
            "ownership_quote": quote}, ""


class OwnershipReader:
    def __init__(self, llm_factory: Callable[[], Any] | None = None) -> None:
        self._factory = llm_factory

    def _llm(self):
        if self._factory is not None:
            return self._factory()
        from alphadesk.agents.base import get_llm

        return get_llm("chief")

    async def read(self, name: str, description: str,
                   covered_names: Iterable[str] = ()) -> tuple[dict | None, str]:
        from alphadesk.config import settings

        llm = self._llm()
        if not getattr(llm, "enabled", False):
            return None, "ownership model is off"
        try:
            data, _ms = await llm.complete_json(
                system=OWNERSHIP_SYSTEM, user=f"COMPANY: {name}\nDESCRIPTION: {description}",
                model=settings.chief_model, max_tokens=OWNERSHIP_MAX_TOKENS,
                reasoning_effort="low")
        except Exception as exc:
            return None, f"ownership call failed: {exc}"
        return validate_ownership(data, description, covered_names)


class CompanyFactsIndex:
    """The stored facts, indexed for lookup. Rehydrated at startup; degrades to empty."""

    def __init__(self, store=None) -> None:
        self.store = store
        self._by_symbol: dict[str, CompanyFacts] = {}

    async def load(self) -> int:
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_company_facts()
        except Exception as exc:
            log.warning("could not load company facts (%s)", exc)
            return 0
        self._by_symbol = {r["symbol"]: CompanyFacts(**{**r, "extracted_at": str(r.get("extracted_at", ""))})
                           for r in rows}
        return len(self._by_symbol)

    async def save(self, facts: CompanyFacts) -> None:
        self._by_symbol[facts.symbol] = facts
        if self.store is not None:
            try:
                await self.store.save_company_facts({
                    "symbol": facts.symbol, "founded_year": facts.founded_year,
                    "founded_year_quote": facts.founded_year_quote, "ownership": facts.ownership,
                    "ownership_parent": facts.ownership_parent,
                    "ownership_parent_country": facts.ownership_parent_country,
                    "ownership_quote": facts.ownership_quote, "source": facts.source,
                    "extracted_at": facts.extracted_at})
            except Exception as exc:
                log.warning("could not persist facts for %s (%s)", facts.symbol, exc)

    def get(self, symbol: str) -> CompanyFacts | None:
        return self._by_symbol.get(symbol)

    def __len__(self) -> int:
        return len(self._by_symbol)

    def fields_for(self, symbol: str) -> dict[str, Any]:
        """What a query can filter on, merged into the symbol's fundamentals row."""
        facts = self._by_symbol.get(symbol)
        if facts is None:
            return {}
        return {"founded_year": facts.founded_year, "ownership": facts.ownership}

    def dump(self, path) -> int:
        import json
        from dataclasses import asdict
        from pathlib import Path

        rows = [asdict(f) for _, f in sorted(self._by_symbol.items())]
        Path(path).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        return len(rows)

    def load_file(self, path) -> int:
        import json
        from pathlib import Path

        try:
            rows = json.loads(Path(path).read_text(encoding="utf-8"))
            self._by_symbol = {r["symbol"]: CompanyFacts(**r) for r in rows}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("could not load company facts from %s (%s)", path, exc)
            return 0
        return len(self._by_symbol)


async def facts_universe(adapter, reader: OwnershipReader, index: CompanyFactsIndex,
                         symbols: list[str], names: dict[str, str] | None = None,
                         pause: float = 0.0, reasons: dict[str, str] | None = None) -> dict[str, int]:
    """Read the facts of every symbol not already in the index. One bad symbol costs only itself.

    Founding years are read by code for every symbol with a summary; the ownership model is asked
    only about summaries that contain an evidence phrase, one call at a time, `pause` seconds apart."""
    counts = {"read": 0, "skipped_existing": 0, "no_description": 0, "founded_year": 0,
              "ownership_asked": 0, "ownership_found": 0, "ownership_failed": 0}
    for symbol in symbols:
        if index.get(symbol) is not None:
            counts["skipped_existing"] += 1
            continue
        try:
            description = await asyncio.to_thread(adapter.business_summary, symbol)
        except Exception as exc:
            log.warning("no business summary for %s: %s", symbol, exc)
            counts["no_description"] += 1
            continue
        if not description:
            counts["no_description"] += 1
            continue
        facts = CompanyFacts(symbol=symbol)
        year = founded_year(description)
        if year is not None:
            facts.founded_year, facts.founded_year_quote = year
            counts["founded_year"] += 1
        if has_ownership_evidence(description):
            counts["ownership_asked"] += 1
            found, why = await reader.read((names or {}).get(symbol, symbol), description,
                                           (names or {}).values())
            if found:
                facts.ownership = found["ownership"]
                facts.ownership_parent = found["ownership_parent"]
                facts.ownership_parent_country = found["ownership_parent_country"]
                facts.ownership_quote = found["ownership_quote"]
                counts["ownership_found"] += 1
            elif why.startswith("ownership call failed"):
                # A failed call is not a "nothing stated": leave the symbol out so a rerun asks again.
                counts["ownership_failed"] += 1
                if reasons is not None:
                    reasons[symbol] = why
                continue
            elif reasons is not None:
                reasons[symbol] = why
            if pause:
                await asyncio.sleep(pause)
        await index.save(facts)
        counts["read"] += 1
    return counts
