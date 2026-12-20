"""Which listed companies are PSUs, from the government's own list (H14).

DIPAM (Department of Investment and Public Asset Management, Ministry of Finance) publishes the
listed CPSEs and the listed public sector financial institutions. `reference/psu_listed.json` holds
the names as DIPAM prints them, the category and parent it states, and our universe symbol where
the published name matched a universe company when the file was built. Only rows WITH a symbol
count: a name is never matched at runtime, because a fuzzy name match is a guess attached to a
real company.

DIPAM is authoritative for "psu". The model's reading of the company's own description
(data/company_facts.py) still supplies "mnc", and "psu" for companies DIPAM does not list (DIPAM
lists central PSUs only, so a state-government company is never on it). Every claim keeps its
source, so a row says which source said what; a disagreement is shown, never resolved silently.

A missing, unreadable or expired file is `None`: "ownership not available", never "no PSUs".
To refresh: re-read both DIPAM pages (urls in the file), redo the name match, set `retrieved_on`.
"""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import dataclass
from datetime import date
from typing import Any

log = logging.getLogger(__name__)

REFERENCE = pathlib.Path(__file__).parent / "reference" / "psu_listed.json"

# Counted from `retrieved_on` (when we last read the pages). Membership changes rarely - a listing,
# a strategic sale - but a stale list silently keeps a privatised company in. Same policy bounds as
# the AMFI size bands (data/size_bands.py); not fitted numbers.
WARN_AFTER_DAYS = 220
EXPIRE_AFTER_DAYS = 400

CATEGORY_LABEL = {"cpse": "listed CPSE", "pfi": "listed public sector financial institution"}


@dataclass(frozen=True)
class PsuEntry:
    symbol: str
    name: str            # as DIPAM prints it
    category: str        # "cpse" | "pfi"
    parent: str | None   # the CPSE parent DIPAM states for a listed subsidiary


@dataclass(frozen=True)
class PsuList:
    by_symbol: dict[str, PsuEntry]
    source: str
    retrieved_on: date
    page_last_updated: date | None
    unmatched: int       # DIPAM rows with no universe symbol: not counted, and said so

    def citation(self) -> str:
        updated = (f", page last updated {self.page_last_updated.isoformat()}"
                   if self.page_last_updated else "")
        return f"DIPAM list of listed CPSEs/PFIs (retrieved {self.retrieved_on.isoformat()}{updated})"


def load_psu_list(path: pathlib.Path | str = REFERENCE, today: date | None = None) -> PsuList | None:
    """The stored list, or None when the file is missing, unreadable, empty or expired."""
    try:
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        retrieved = date.fromisoformat(raw["retrieved_on"])
        updated = raw.get("page_last_updated_iso")
        by_symbol: dict[str, PsuEntry] = {}
        unmatched = 0
        for row in raw["entries"]:
            symbol = row.get("symbol")
            if not symbol:
                unmatched += 1
                continue
            if row["category"] not in CATEGORY_LABEL:
                raise ValueError(f"unknown DIPAM category {row['category']!r}")
            by_symbol[str(symbol)] = PsuEntry(symbol=str(symbol), name=str(row["name"]),
                                              category=row["category"], parent=row.get("parent"))
        psu = PsuList(by_symbol=by_symbol, source=str(raw["source"]), retrieved_on=retrieved,
                      page_last_updated=date.fromisoformat(updated) if updated else None,
                      unmatched=unmatched)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.error("DIPAM PSU list unusable (%s): PSU queries will be unavailable", exc)
        return None
    if not psu.by_symbol:
        log.error("DIPAM PSU list has no universe symbols; PSU queries will be unavailable")
        return None
    age = ((today or date.today()) - psu.retrieved_on).days
    if age > EXPIRE_AFTER_DAYS:
        log.error("DIPAM PSU list is %d days old (limit %d); refusing it: PSU queries will be "
                  "unavailable until it is re-read", age, EXPIRE_AFTER_DAYS)
        return None
    if age > WARN_AFTER_DAYS:
        log.warning("DIPAM PSU list is %d days old; re-read it before %d days", age,
                    EXPIRE_AFTER_DAYS)
    return psu


_MODEL_SOURCE = "the company's own description, read by a model; the quote was checked by code"


def merge_ownership(symbol: str, facts: Any, psu: PsuList | None) -> dict[str, Any]:
    """The ownership fields of one fundamentals row, from DIPAM and from the model's reading.

    `facts` is the symbol's CompanyFacts (None = never read); `psu` the loaded list (None =
    unavailable). Keys, each present only when its source was available:
      psu_listed       True / False from DIPAM; None when the list is unavailable
      ownership_model  the model's class ("psu" / "mnc" / None = not stated)
      ownership        the merged class; absent when neither source was available
      ownership_claims every source's claim, so a reader sees who said what
      ownership_source one line for research and the row
    """
    out: dict[str, Any] = {"psu_listed": None if psu is None else symbol in psu.by_symbol}
    claims: list[dict[str, Any]] = []
    entry = psu.by_symbol.get(symbol) if psu is not None else None
    if psu is not None:
        claims.append({"source": "dipam", "class": "psu" if entry else None,
                       "listed": entry is not None, "citation": psu.citation(),
                       "retrieved_on": psu.retrieved_on.isoformat(),
                       **({"category": entry.category, "dipam_name": entry.name,
                           "parent": entry.parent} if entry else {})})
    model = getattr(facts, "ownership", None) if facts is not None else None
    if facts is not None:
        out["ownership_model"] = model
        if model is not None:
            claims.append({"source": "model", "class": model, "quote": facts.ownership_quote,
                           "parent": facts.ownership_parent,
                           "parent_country": facts.ownership_parent_country})
    if psu is None and facts is None:
        return out

    if entry is not None:
        merged = "psu"
        line = f"on the {psu.citation()} as a {CATEGORY_LABEL[entry.category]}"
        if entry.parent:
            line += f" (parent: {entry.parent})"
        if model == "mnc":
            line += ("; the company's description was read by a model as an MNC"
                     f" (parent: {facts.ownership_parent}) - the two sources disagree")
    elif model is not None:
        merged = model
        line = _MODEL_SOURCE
        if model == "psu":
            line += ("; not on the " + psu.citation() if psu is not None
                     else "; DIPAM's list was unavailable to confirm it")
    else:
        merged = None
        line = ""
    out.update({"ownership": merged, "ownership_claims": claims})
    if line:
        out["ownership_source"] = line
    return out
