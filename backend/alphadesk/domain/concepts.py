"""The concept catalogue and the QueryPlan (QUERY_ROUTING §4, H4).

A **concept** is something a user can ask for: a sector, a size band, a horizon, a numeric
constraint, and later presets and tilts. The catalogue is the *only* vocabulary the query reader
may use, so it is also the guard: whatever the model returns is validated against it, and anything
that is not a catalogue id with declared parameters is dropped into `ignored` - never used.

A `QueryPlan` therefore never contains a ticker, a weight, a threshold the user did not state, or an
algorithm name. Those belong to the router and to `algo/`, not to a model's output.

Only concepts that WORK are listed as `exists`. A concept that is not built yet is either absent or
carries `status="blocked"` with its reason, so the reader can say "unavailable: needs X" instead of
silently dropping the word.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

Kind = Literal["filter", "preset", "tilt", "horizon", "constraint", "ownership"]
Status = Literal["exists", "new", "blocked"]


@dataclass(frozen=True)
class ParamSpec:
    """A declared parameter: a value from `choices`, or a number within `[low, high]`."""

    choices: tuple[str, ...] | None = None
    low: float | None = None
    high: float | None = None

    def accepts(self, value: Any) -> bool:
        if self.choices == ():                     # any short string; the caller checks the vocabulary
            return isinstance(value, str) and 0 < len(value) <= 60
        if self.choices is not None:
            return isinstance(value, str) and value in self.choices
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return (self.low is None or value >= self.low) and (self.high is None or value <= self.high)


@dataclass(frozen=True)
class Concept:
    id: str
    kind: Kind
    triggers: tuple[str, ...] = ()
    params: dict[str, ParamSpec] = field(default_factory=dict)
    # Weight deltas for a tilt, or the profile id for a preset / size band. Filled by the tasks that
    # introduce them; the catalogue itself never holds a weight the user did not ask for.
    profile: str | None = None
    tilt: dict[str, float] | None = None
    research_questions: tuple[str, ...] = ()
    # Registry ids of the data rules a preset adds to eligibility (defined by the task that builds it).
    eligibility: tuple[str, ...] = ()
    # A short-term technical signal: dropped under a long horizon (§7.2).
    technical: bool = False
    # Size bands a preset is restricted to when the query names no size of its own.
    size_bands: tuple[str, ...] | None = None
    # A preset restricted to companies listed within this many years (needs a listing date).
    max_listing_years: int | None = None
    requires: frozenset[str] = frozenset()
    min_history_bars: int | None = None
    read_as: str = ""
    # What `read_as` becomes once every name in the answer was checked against the rule that the
    # plain wording cannot promise (the startup age rule, P-10). Empty: the wording never changes.
    read_as_checked: str = ""
    status: Status = "exists"
    blocked_reason: str | None = None
    # May the query-reading MODEL name this concept? Constraints and company matches carry numbers
    # or symbols the user typed; they come from the deterministic parser only.
    llm_allowed: bool = True
    # A refusal concept is understood and declined ("intraday": daily data only), not searched.
    refuses: str | None = None


def _c(*concepts: Concept) -> dict[str, Concept]:
    return {c.id: c for c in concepts}


SIZE_BANDS = ("large", "mid", "small")

# Which ownership class a trigger phrase of `filter.ownership` names.
OWNERSHIP_TRIGGERS: dict[str, str] = {
    "psu": "psu", "psus": "psu", "cpse": "psu", "public sector": "psu", "government owned": "psu",
    "government-owned": "psu", "state owned": "psu", "state-owned": "psu",
    "mnc": "mnc", "mncs": "mnc", "multinational": "mnc", "multinationals": "mnc",
}
# Said as what it is: the company's own disclosure states it, and for an MNC the foreign parent is the
# model's reading of the named parent (checked only against the covered companies and a stated country).
OWNERSHIP_LABEL = {"psu": "PSU (on DIPAM's list, or disclosure states government ownership)",
                   "mnc": "MNC (disclosure names a foreign parent)"}

CATALOGUE: dict[str, Concept] = _c(
    Concept("filter.sector", "filter", params={"name": ParamSpec(choices=())},
            read_as="{name}", requires=frozenset({"sector"})),
    Concept("filter.industry", "filter", params={"name": ParamSpec(choices=())},
            read_as="{name}", requires=frozenset({"company_tags"})),
    Concept("filter.size", "filter",
            triggers=("large cap", "mid cap", "mid tier", "midcap", "small cap", "small companies"),
            params={"band": ParamSpec(choices=SIZE_BANDS)}, read_as="{band} cap",
            requires=frozenset({"market_cap", "size_cutoffs"})),
    Concept("filter.company", "filter", params={"symbol": ParamSpec(choices=())},
            read_as="company: {symbol}", llm_allowed=False),
    # Ownership comes from the company's own disclosure (company_facts), by the keywords below only:
    # the model never names it. Each class's trigger phrases are in OWNERSHIP_TRIGGERS.
    Concept("filter.ownership", "ownership",
            triggers=("psu", "psus", "cpse", "public sector", "government owned", "government-owned",
                      "state owned", "state-owned", "mnc", "mncs", "multinational", "multinationals"),
            params={"class": ParamSpec(choices=("psu", "mnc"))}, read_as="{class}",
            llm_allowed=False),
    Concept("horizon.swing", "horizon",
            triggers=("short term", "short-term", "swing", "swing trading", "weeks"),
            read_as="swing (weeks)"),
    Concept("horizon.positional", "horizon",
            triggers=("medium term", "medium-term", "positional", "1-3 months", "few months"),
            read_as="positional (1-3 months)"),
    Concept("horizon.long", "horizon",
            triggers=("long term", "long-term", "for years", "sip", "retirement", "retire"),
            read_as="long term"),
    Concept("horizon.intraday", "horizon",
            triggers=("intraday", "scalping", "day trading", "for today", "today"),
            read_as="intraday", refuses="daily data only; intraday is not supported"),
)

# Numeric constraints come from the deterministic parser (`themes.py`), one concept per field, so a
# model cannot state a number the user did not.
for _field in ("pe", "debt_equity", "roce", "rev_growth_yoy", "profit_growth_yoy", "market_cap",
               "return_6m", "promoter_pledge", "price"):
    CATALOGUE[f"constraint.{_field}"] = Concept(
        f"constraint.{_field}", "constraint",
        params={"operator": ParamSpec(choices=("<=", ">=")),
                "value": ParamSpec(low=-1e12, high=1e12)},
        read_as=_field.replace("_", " "), requires=frozenset({_field}), llm_allowed=False)


# Tilts (QUERY_ROUTING §5.4): they change the sleeve weights, not who is eligible. The weights are
# DECLARED PRIORS, chosen before looking at any result and never tuned to the mock; Stage 6 (IC with
# Benjamini-Hochberg across profiles) is what decides whether one earns its place.
TILT_WEIGHTS: dict[str, dict[str, float]] = {
    "tilt.growth": {"growth": 0.50, "momentum": 0.20, "quality": 0.20, "value": 0.10},
    "tilt.value": {"value": 0.50, "quality": 0.30, "momentum": 0.20},
    "tilt.momentum": {"momentum": 0.60, "quality": 0.20, "low_vol": 0.20},
    "tilt.quality": {"quality": 0.60, "low_vol": 0.20, "value": 0.20},
    "tilt.defensive": {"low_vol": 0.60, "quality": 0.30, "value": 0.10},
    # Technical tilts (H17): their own sleeve dominates, as the other tilts' does; the rest keeps an
    # oversold junk name or a breakout in a broken business from topping the list.
    "tilt.contrarian": {"reversion": 0.60, "quality": 0.20, "value": 0.20},
    "tilt.breakout": {"breakout": 0.60, "momentum": 0.20, "quality": 0.20},
}
_TECHNICAL_TILTS = frozenset({"tilt.contrarian", "tilt.breakout"})
_TILT_QUESTIONS = {
    "tilt.contrarian": (
        "Why has the price fallen: is there news (a results miss, guidance cut, regulatory or "
        "governance problem) that makes the fall a repricing rather than an overreaction?",),
    "tilt.breakout": (
        "What is behind the move and the volume: results, an order win, a block deal, or "
        "speculative trading with no news?",),
}
_TILT_TRIGGERS = {
    "tilt.growth": ("growth", "fast growing", "high growth"),
    "tilt.value": ("value", "cheap", "undervalued"),
    "tilt.momentum": ("momentum", "trending", "strong stocks"),
    "tilt.quality": ("quality", "strong business", "compounders"),
    "tilt.defensive": ("defensive", "stable", "low volatility"),
    "tilt.contrarian": ("oversold", "beaten down", "beaten-down", "mean reversion",
                        "mean reverting", "contrarian"),
    "tilt.breakout": ("breakout", "breakouts", "breaking out", "near highs", "near high",
                      "near 52 week high", "new highs"),
}
for _tid, _weights in TILT_WEIGHTS.items():
    CATALOGUE[_tid] = Concept(
        _tid, "tilt", triggers=_TILT_TRIGGERS[_tid], tilt=dict(_weights),
        technical=_tid in _TECHNICAL_TILTS, research_questions=_TILT_QUESTIONS.get(_tid, ()),
        read_as="tilted to " + _tid.split(".")[1])


CATALOGUE["preset.beginner"] = Concept(
    "preset.beginner", "preset",
    triggers=("beginner", "beginners", "safe", "starter", "first time", "low risk", "new investor"),
    profile="preset.beginner", size_bands=("large", "mid"),
    eligibility=("beginner.volatility", "beginner.liquidity", "beginner.distress", "beginner.beta"),
    research_questions=(
        "Is there anything a first-time investor would regret not knowing: governance concerns, "
        "promoter pledges, pending litigation, or a business that swings hard with the cycle?",),
    requires=frozenset({"market_cap", "size_cutoffs"}),
    read_as="Beginner-safe: large/mid cap, below-median volatility, liquid, clean books")


CATALOGUE["preset.startup"] = Concept(
    "preset.startup", "preset",
    triggers=("startup", "startups", "new age", "new-age", "next big thing", "recently listed",
              "recent ipo", "ipo stocks", "new listing", "new listings"),
    profile="preset.startup", max_listing_years=5, min_history_bars=64,
    requires=frozenset({"listing_date"}),
    research_questions=(
        "What is the path to profitability and how much cash does it need? Are promoters or early "
        "investors selling after the lock-in ends? What protects the business from competitors?",),
    # Says what the rule does. 'Listed within 5 years' also passes demergers of old businesses
    # (TMCV, JIOFIN) and IPOs of mature companies (HYUNDAI); no feed records how a company listed
    # or when it was founded. Narrowed only once tags hold both, with quotes (NEXT_FIXES P-10).
    read_as="Recently listed, including demergers and IPOs of established companies "
            "(last 5 years), ranked for growth and cash runway",
    # Used only when every name in the answer was checked against its quoted founding year. The
    # listing route (IPO / demerger) is still not checked: no disclosure states it.
    read_as_checked="Recently listed companies founded within 20 years of listing (last 5 years; "
                    "listing route not checked), ranked for growth and cash runway")


# H10. Eligibility and features live in `algo/dividend.py`; the rule id below is its
# `ELIGIBILITY_RULE`. Needs the dividend SERIES from the adapter ("dividends").
CATALOGUE["preset.dividend"] = Concept(
    "preset.dividend", "preset",
    triggers=("dividend", "dividends", "dividend paying", "dividend-paying", "dividend yield",
              "income", "income stocks", "yield", "high yield", "passive income"),
    profile="preset.dividend",
    eligibility=("dividend.paid_each_of_last_3_fy",),
    requires=frozenset({"dividends"}),
    research_questions=(
        "Is the dividend at risk of a cut: falling profit or operating cash flow, rising debt, or a "
        "payout above what the business earns? Was any payment in the last year a one-off special "
        "dividend that inflates the trailing yield?",),
    read_as="Dividend payers: paid in each of the last 3 financial years, ranked for yield, cover "
            "and consistency")


CATALOGUE["preset.turnaround"] = Concept(
    "preset.turnaround", "preset",
    triggers=("turnaround", "turnarounds", "turn around", "turning around", "recovery",
              "comeback", "comebacks"),
    profile="preset.turnaround",
    eligibility=("turnaround.piotroski_delta", "turnaround.altman_exit"),
    research_questions=(
        "Is the improvement in the accounts operating (margins, cash flow, debt repaid) or "
        "one-off (an asset sale, a tax credit, an accounting change)? What changed in the "
        "business or its management, and has the reason for the earlier decline gone away?",),
    read_as="Turnaround: F-score up 2+ year on year, or Altman Z out of distress")


def register(concept: Concept) -> None:
    """Add a concept (used by the tasks that build presets and tilts, and by tests)."""
    CATALOGUE[concept.id] = concept


def of_kind(kind: Kind, *, llm_only: bool = False, usable_only: bool = True) -> list[Concept]:
    return [c for c in CATALOGUE.values()
            if c.kind == kind and (not llm_only or c.llm_allowed)
            and (not usable_only or c.status == "exists")]


# ------------------------------------------------------------------------------------------ plan


@dataclass(frozen=True)
class ConceptUse:
    id: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "params": dict(sorted(self.params.items()))}


@dataclass(frozen=True)
class Ignored:
    text: str
    why: str

    def to_dict(self) -> dict:
        return {"text": self.text, "why": self.why}


@dataclass(frozen=True)
class QueryPlan:
    text: str
    concepts: tuple[ConceptUse, ...]
    ignored: tuple[Ignored, ...] = ()
    alternatives: tuple["QueryPlan", ...] = ()
    source: Literal["llm", "keywords"] = "keywords"

    def ids(self) -> list[str]:
        return [c.id for c in self.concepts]

    def get(self, concept_id: str) -> list[ConceptUse]:
        return [c for c in self.concepts if c.id == concept_id]

    def to_dict(self) -> dict:
        return {"text": self.text, "concepts": [c.to_dict() for c in self.concepts],
                "ignored": [i.to_dict() for i in self.ignored], "source": self.source}

    @property
    def plan_hash(self) -> str:
        return "sha256:" + canonical_hash({"concepts": [c.to_dict() for c in self.concepts]})


def canonical_hash(obj: Any) -> str:
    """sha256 of the canonical JSON: sorted keys, no whitespace, so equal plans hash equal."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def validate_uses(items: Any, *, from_model: bool = True) -> tuple[list[ConceptUse], list[Ignored]]:
    """Turn a model's `[{"id": ..., "params": {...}}]` into concept uses, dropping the rest.

    An unknown id, a concept the model may not name, an undeclared parameter, or a parameter value
    outside its spec is dropped and reported. This is the guard behind "the LLM never picks an
    algorithm, sets a weight, invents a threshold or names a ticker" (§8.4).
    """
    uses: list[ConceptUse] = []
    ignored: list[Ignored] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or "id" not in item:
            ignored.append(Ignored(repr(item)[:60], "not a concept use"))
            continue
        concept = CATALOGUE.get(str(item["id"]))
        if concept is None or concept.status != "exists":
            ignored.append(Ignored(str(item["id"]), "not a concept in the catalogue"))
            continue
        if from_model and not concept.llm_allowed:
            ignored.append(Ignored(concept.id, "this comes from the query's own words, not the model"))
            continue
        raw = item.get("params") or {}
        if not isinstance(raw, dict):
            ignored.append(Ignored(concept.id, "params must be an object"))
            continue
        params: dict[str, Any] = {}
        bad = False
        for key, value in raw.items():
            spec = concept.params.get(key)
            if spec is None:
                ignored.append(Ignored(f"{concept.id}.{key}", "not a declared parameter"))
                bad = True
            elif not spec.accepts(value):
                ignored.append(Ignored(f"{concept.id}.{key}={value!r}", "outside the declared values"))
                bad = True
            else:
                params[key] = value
        if bad or any(k not in params for k in concept.params):
            if not bad:
                ignored.append(Ignored(concept.id, "missing a required parameter"))
            continue
        uses.append(ConceptUse(concept.id, params))
    return uses, ignored


def match_triggers(text: str, kinds: tuple[Kind, ...],
                   skip: frozenset[str] | set[str] = frozenset()) -> list[tuple[Concept, str]]:
    """Concepts of the given kinds whose trigger phrase appears in `text` as whole words.

    The longest phrase wins, and a phrase consumed by one concept is not matched again, so
    "long term" is horizon.long once and never also "term". Company names are never matched here.
    Phrases in `skip` are left alone (the numeric parser owns them).
    """
    import re

    lowered = f" {text.lower()} "
    hits: list[tuple[Concept, str]] = []
    phrases = sorted(
        ((t, c) for c in CATALOGUE.values() if c.kind in kinds and c.status == "exists"
         for t in c.triggers if t not in skip),
        key=lambda tc: (-len(tc[0]), tc[0]))
    for phrase, concept in phrases:
        pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
        if re.search(pattern, lowered):
            lowered = re.sub(pattern, " ", lowered)
            hits.append((concept, phrase))       # every phrase that matched, so all are consumed
    return hits


def strip_triggers(text: str, phrases: list[str]) -> str:
    import re

    out = f" {text} "
    for phrase in sorted(phrases, key=len, reverse=True):
        out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(phrase)}(?![A-Za-z0-9])", " ", out,
                     flags=re.IGNORECASE)
    return " ".join(out.split())
