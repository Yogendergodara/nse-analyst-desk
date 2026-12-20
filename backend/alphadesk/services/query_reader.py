"""Stage 1 and 2 of the filtered Top 10: read the query, resolve it on the real universe (P-9).

The LLM's only job here is to turn words into filters, and the filters are drawn from a
fixed vocabulary - the sectors this universe actually has, the size bands, the industry
tags already on file - so a reading cannot contain a ticker or invent a sector. Anything
outside the vocabulary is discarded and reported. If the model is down or says nothing
usable, the deterministic keyword parser (`themes.parse_query`) answers instead.

Resolving is plain filtering over the real universe. When nothing matches, `closest_matches`
relaxes one filter at a time and reports the nearest real matches for a *separate,
labelled* section - never mixed into the main list, and never the whole universe.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

from alphadesk.agents.contracts import register_prompt
from alphadesk.algo import dividend, new_listing
from alphadesk.domain import concepts
from alphadesk.services import fuzzy, themes
from alphadesk.services.filtered_top import Closest, Eligible

log = logging.getLogger(__name__)

SIZES = ("large", "mid", "small")
HORIZONS = ("intraday", "swing", "positional", "long")
# Kinds of concept recognised from the catalogue's trigger phrases. Grown as each kind is built.
TRIGGER_KINDS: tuple = ("horizon", "tilt", "preset", "ownership")
MAX_TILTS = 2
MAX_CLOSEST_SYMBOLS = 30
# The reply is a few hundred characters of JSON, but a reasoning model (gpt-oss) spends its token
# budget thinking first and is cut off mid-object when the cap is small: at 200 it failed 21% of
# reads, and 96% once each concept carries a quote. Measured values: docs/TRACKER.md, 2026-10-13.
READER_MAX_TOKENS = 1500

# Phrases that name a size band. Taken out of the text BEFORE the keyword parser sees it:
# `themes.py` maps "mid cap" to `market_cap <=`, which reads "at most", so a mid-cap
# query included small caps, and words like "tier" became name filters.
_SIZE_PHRASES: dict[str, list[str]] = {
    "large": ["large cap", "large-cap", "largecap", "large caps", "large company",
              "large companies", "large firms", "big cap", "big companies", "big company",
              "top tier", "large tier", "large stocks", "big stocks"],
    "mid": ["mid cap", "mid-cap", "midcap", "mid caps", "mid tier", "mid-tier", "midtier",
            "middle tier", "medium cap", "medium companies", "mid companies", "mid company",
            "mid stocks", "medium company"],
    "small": ["small cap", "small-cap", "smallcap", "small caps", "small company",
              "small companies", "small firms", "small stocks", "tiny companies"],
}
_SIZE_LABEL = {"large": "Large cap", "mid": "Mid cap", "small": "Small cap"}

QUERY_READER_SYSTEM = """You turn a user's request for stocks into filters. You do not name
stocks, tickers or companies, and you do not rank anything.

Use ONLY these vocabularies, exactly as written:
- sectors: the list given
- industries: the list given (may be empty)
- size: "large", "mid", "small" or null
- horizon: "intraday", "swing", "positional", "long" or null
- preset: one id from the list given, or null
- tilts: ids from the list given (at most two), or []

Leave a field empty if the request does not ask for it. Every value you give must carry a
"quote": the exact words of the REQUEST that asked for it, copied word for word. If you cannot
point to words in the request that ask for a value, do not give that value. Do not add a value
because it seems to go with something the request said; only what the words ask for. A value
whose quote is not in the request is thrown away.

Reply with ONE JSON object; a list takes {"value", "quote"} objects, a single field takes one:
{"sectors": [{"value": "<sector>", "quote": "<words>"}], "industries": [],
 "size": {"value": "mid", "quote": "<words>"} or null, "horizon": null, "preset": null,
 "tilts": []}"""

register_prompt("query_reader", QUERY_READER_SYSTEM)


class SizeBands:
    """Classifies a symbol as large / mid / small cap.

    The published AMFI rule ranks companies against the *whole listed market*, and no
    such ranking is available here. Ranking against our own 154-name universe and calling
    it AMFI would be an invented band, so the default reports itself unavailable and a
    size query says so (NEXT_FIXES P-4).
    """

    available = False

    def band_of(self, symbol: str) -> str | None:
        return None


@dataclass
class Filters:
    sectors: list[str] = field(default_factory=list)
    industries: list[str] = field(default_factory=list)
    size: str | None = None
    horizon: str = "swing"
    preset: str | None = None                       # a preset concept id, e.g. "preset.dividend"
    tilts: list[str] = field(default_factory=list)  # tilt concept ids, at most two
    # A second preset named in the same query ("safe dividend stocks"): its eligibility applies,
    # its profile does not (§7.2). At most one.
    secondary_presets: list[str] = field(default_factory=list)
    # "psu" or "mnc", from the company's own disclosure (company_facts); named by keywords only.
    ownership: str | None = None

    def to_dict(self) -> dict:
        return {"sectors": self.sectors, "industries": self.industries,
                "size": self.size, "horizon": self.horizon,
                "preset": self.preset, "tilts": self.tilts,
                "secondary_presets": self.secondary_presets, "ownership": self.ownership}


@dataclass
class QueryReading:
    text: str
    filters: Filters
    intent: themes.QueryIntent
    source: str = "keywords"                       # "llm" | "keywords"
    ignored: list[str] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)   # field -> "llm" | "keywords"
    # Typos and plurals the reader fixed before reading ("tire" -> "tier"), shown to the user.
    corrections: list[dict] = field(default_factory=list)
    # Whether the model read this query: {"model": used|failed|off, "notice": str|None, "detail"}.
    # Shown as its own notice, because "read by keywords" changes how much to trust the reading.
    reader: dict = field(default_factory=lambda: dict(READER_OFF))
    # Set by `resolve_reading` when every name in the answer was checked against its quoted founding
    # year; the startup preset's label then says so (and says what is still not checked).
    age_rule_applied: bool = False

    @classmethod
    def from_filters(cls, text: str, sectors=(), industries=(), size=None) -> "QueryReading":
        return cls(text=text, filters=Filters(list(sectors), list(industries), size),
                   intent=themes.QueryIntent(query=text), source="keywords")

    @property
    def plan(self) -> concepts.QueryPlan:
        """This reading as a QueryPlan: catalogue concepts only, never a symbol from a model."""
        f = self.filters
        uses = [concepts.ConceptUse("filter.sector", {"name": s}) for s in f.sectors]
        uses += [concepts.ConceptUse("filter.industry", {"name": i}) for i in f.industries]
        if f.size:
            uses.append(concepts.ConceptUse("filter.size", {"band": f.size}))
        if f.ownership:
            uses.append(concepts.ConceptUse("filter.ownership", {"class": f.ownership}))
        uses += [concepts.ConceptUse("filter.company", {"symbol": s}) for s in self.intent.names]
        for c in self.intent.constraints:
            uses.append(concepts.ConceptUse(f"constraint.{c.field}",
                                            {"operator": c.operator, "value": c.value}))
        if f.preset:
            uses.append(concepts.ConceptUse(f.preset))
            # After the primary: the router takes the first preset as primary, the rest secondary.
            uses += [concepts.ConceptUse(p) for p in f.secondary_presets]
        uses += [concepts.ConceptUse(t) for t in f.tilts]
        if f.horizon != "swing":
            uses.append(concepts.ConceptUse(f"horizon.{f.horizon}"))
        ignored = [concepts.Ignored(i["text"], i["why"]) for i in self.intent.ignored]
        return concepts.QueryPlan(text=self.text, concepts=tuple(uses), ignored=tuple(ignored),
                                  source=self.source)

    @property
    def names(self) -> list[str]:
        """Symbols of the companies the query named (full name or exact ticker)."""
        return self.intent.names

    def describe(self, without: str | None = None) -> str:
        parts: list[str] = []
        f = self.filters
        if without != "sector":
            parts += [*f.sectors, *f.industries]
        if f.size and without != "size":
            parts.append(_SIZE_LABEL[f.size])
        if f.ownership and without != "ownership":
            parts.append(concepts.OWNERSHIP_LABEL[f.ownership])
        if f.preset and without != "preset" and f.preset in concepts.CATALOGUE:
            concept = concepts.CATALOGUE[f.preset]
            label = (concept.read_as_checked if self.age_rule_applied and concept.read_as_checked
                     else concept.read_as)
            if f.size and concept.size_bands and f.size not in concept.size_bands:
                # The user asked for a size the preset does not cover: the size is theirs, the
                # preset's other rules stay, and the label must not claim the old size rule.
                label = label.split(":")[0] + " (size rule overridden by your request)"
            parts.append(label)
            # A secondary preset adds its rules, not its ranking: "Beginner-safe ... · Dividend payers".
            parts += [concepts.CATALOGUE[p].read_as.split(":")[0]
                      for p in f.secondary_presets if p in concepts.CATALOGUE]
        if without != "name" and self.intent.names:
            parts.append("company: " + ", ".join(self.intent.name_labels or self.intent.names))
        parts += [c.describe() for c in self.intent.constraints if c.describe() != without]
        return " · ".join(parts) if parts else "no filter understood"

    @property
    def read_as(self) -> str:
        return self.describe()

    @property
    def signature(self) -> str:
        f = self.filters
        return "|".join([
            ",".join(sorted(s.lower() for s in f.sectors)),
            ",".join(sorted(s.lower() for s in f.industries)),
            f.size or "", f.horizon, f.ownership or "",
            ",".join(sorted(c.describe() for c in self.intent.constraints)),
            ",".join(sorted(self.intent.names)),
            # The preset and tilts change what research is asked ("top startups" and "safe stocks
            # for beginners" read the same filters otherwise), so they key the verdict cache too.
            f.preset or "", ",".join(sorted(f.tilts)), ",".join(sorted(f.secondary_presets)),
        ])

    def to_dict(self) -> dict:
        return {"text": self.read_as, "query": self.text, "source": self.source,
                "filters": self.filters.to_dict(), "ignored": self.ignored,
                "sources": self.sources, "corrections": self.corrections, "reader": self.reader,
                "constraints": [c.describe() for c in self.intent.constraints]}


def apply_correction(reading: QueryReading, sector: str | None = None,
                     size: str | None = None, drop: tuple[str, ...] = ()) -> QueryReading:
    """The user's own correction of a reading: replace the sector, replace the size, or drop a
    filter ('sector', 'size', 'name', or a constraint's text). Whatever the user set is marked
    'user' in `sources`, and nothing else is re-guessed."""
    f = reading.filters
    sources = dict(reading.sources)
    sectors, industries, new_size = list(f.sectors), list(f.industries), f.size
    intent = reading.intent
    if "sector" in drop:
        sectors, industries = [], []
    if "size" in drop:
        new_size = None
    ownership = None if "ownership" in drop else f.ownership
    preset, tilts, secondary = f.preset, list(f.tilts), list(f.secondary_presets)
    if "preset" in drop:
        preset, secondary = None, []
    if "tilts" in drop:
        tilts = []
    if "name" in drop:
        intent = dataclasses.replace(intent, names=[], name_labels=[])
    kept = [c for c in intent.constraints if c.describe() not in drop]
    if len(kept) != len(intent.constraints):
        intent = dataclasses.replace(intent, constraints=kept)
    if sector:
        sectors, industries = [sector], []
        sources["sectors"] = "user"
    if size:
        new_size = size
        sources["size"] = "user"
    return dataclasses.replace(
        reading, filters=dataclasses.replace(f, sectors=sectors, industries=industries, size=new_size,
                                             preset=preset, tilts=tilts,
                                             secondary_presets=secondary, ownership=ownership),
        intent=intent, sources=sources)


# ---------------------------------------------------------------------------- reading

_DEFAULT = object()


def _default_llm():
    from alphadesk.agents.base import get_llm

    return get_llm("chief")


def _extract_size(text: str) -> tuple[str | None, str]:
    """(band, text with the size phrase removed)."""
    lowered = text.lower()
    for band, phrases in _SIZE_PHRASES.items():
        for phrase in sorted(phrases, key=len, reverse=True):
            pattern = rf"(?<![a-z]){re.escape(phrase)}(?![a-z])"
            if re.search(pattern, lowered):
                return band, re.sub(pattern, " ", lowered)
    return None, lowered


KEYWORDS_NOTICE = "AI reading unavailable, read by keywords"
READER_OFF = {"model": "off", "notice": KEYWORDS_NOTICE, "detail": "no model configured"}

_VOCAB: tuple[set[str], set[str], set[str]] | None = None


def _vocabulary() -> tuple[set[str], set[str], set[str]]:
    """(single words, two-word phrases, words to leave alone) the fuzzy reader may correct INTO.

    Built from the catalogue's triggers, the sector words, the constraint words and the size
    phrases - the query's own vocabulary. Company names are deliberately absent."""
    global _VOCAB
    if _VOCAB is not None:
        return _VOCAB
    phrases_raw: set[str] = set()
    phrases_raw |= {t for c in concepts.CATALOGUE.values() if c.status == "exists" for t in c.triggers}
    phrases_raw |= set(themes.THEME_SECTORS)
    phrases_raw |= {w for spec in themes.CONSTRAINTS.values() for w in spec["words"]}
    phrases_raw |= set(themes.SIZE_WORDS)
    phrases_raw |= {p for group in _SIZE_PHRASES.values() for p in group}
    words: set[str] = set()          # whole single-word entries: what a plural or a typo may become
    parts_seen: set[str] = set()     # every word inside any entry: known, but not a correction target
    phrases: set[str] = set()
    for raw in phrases_raw:
        parts = re.findall(r"[a-z]+", raw.lower())
        parts_seen.update(parts)
        if len(parts) == 1:
            words.add(parts[0])
        elif len(parts) == 2:
            phrases.add(" ".join(parts))
    known = (set(parts_seen) | set(themes.RANKING_WORDS) | set(themes.FUNCTION_WORDS)
             | set(themes.LOW_WORDS) | set(themes.HIGH_WORDS) | set(themes.NEGATIONS))
    _VOCAB = (words, phrases, known)
    return _VOCAB


def _catalogue_ids(kind: str) -> list[str]:
    """Ids of the usable concepts of a kind the model may name (the prompt's vocabulary)."""
    return sorted(c.id for c in concepts.of_kind(kind, llm_only=True))


def _canonical(values: Any, vocabulary: list[str], label: str, ignored: list[str]) -> list[str]:
    """Keep only values that are in the vocabulary (case-insensitive), report the rest."""
    lookup = {v.lower(): v for v in vocabulary}
    kept: list[str] = []
    for value in values if isinstance(values, list) else []:
        match = lookup.get(str(value).strip().lower())
        if match:
            if match not in kept:
                kept.append(match)
        else:
            ignored.append(f"{label} '{value}' is not in the vocabulary")
    return kept


def _quoted(raw: Any, many: bool, label: str, query: str, ignored: list[str]) -> list[Any]:
    """The values of a model reply field that quote the query words they came from.

    A concept the model adds because it "goes with" what was said ("startups" -> also small cap)
    has no words of its own to quote, so it is dropped and reported. Quotes are matched against the
    user's own text, whole words only, so a one-letter quote cannot match inside a longer word."""
    haystack = re.sub(r"\s+", " ", query.lower())
    entries = raw if isinstance(raw, list) else ([] if raw is None else [raw])
    if not many:
        entries = entries[:1]
    kept: list[Any] = []
    for entry in entries:
        value = entry.get("value") if isinstance(entry, dict) else entry
        quote = entry.get("quote") if isinstance(entry, dict) else None
        needle = re.sub(r"\s+", " ", str(quote or "").strip().lower())
        if not needle or not re.search(r"[a-z0-9]", needle):
            ignored.append(f"{label} '{value}' dropped: the model gave no words of the query for it")
        elif not re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack):
            ignored.append(f"{label} '{value}' dropped: its quote '{quote}' is not in the query")
        else:
            kept.append(value)
    return kept


async def read_query(
    text: str, universe: list[dict], llm_factory: Callable[[], Any] | None | object = _DEFAULT,
    tag_vocabulary: list[str] | tuple[str, ...] = (),
) -> QueryReading:
    """Read `text` into filters. `llm_factory=None` means no model (keyword parser only)."""
    # Companies the query names come first, and their words are consumed: 'Tata Chemicals' is a
    # company, not also a chemicals filter. Nothing else is ever matched against a name.
    named = themes.company_matches(text, universe)
    # Typos and plurals are fixed AFTER companies were matched on the raw text, and only into the
    # query's own vocabulary, so a typo can never become a company filter.
    words, phrases, known = _vocabulary()
    fixed_text, corrections = fuzzy.correct(
        themes.strip_company_phrases(text, named), words, phrases, known)
    size_words, stripped = _extract_size(fixed_text)
    # Concepts recognised by their catalogue trigger phrases ("long term", "retirement"). Their
    # words are consumed, so they are not also reported as words the parser could not use.
    # Words the numeric parser already owns ("growth", "cheap", "quality", "momentum") are left to
    # it: with a number they stay a constraint ("revenue growth above 20"); without one they are a
    # tilt (below). Everything else in the catalogue is matched here.
    theme_words = {w for spec in themes.CONSTRAINTS.values() for w in spec["words"]}
    trigger_text = stripped
    hits = concepts.match_triggers(stripped, TRIGGER_KINDS, skip=theme_words)
    lowered = text.lower()
    tilt_hits: list[tuple[int, str]] = [
        (lowered.find(phrase), c.id) for c, phrase in hits if c.kind == "tilt"]
    stripped = concepts.strip_triggers(stripped, [phrase for _, phrase in hits])
    intent = themes.parse_query(stripped)
    # Sectors are read from the text BEFORE triggers were removed: a sector phrase can contain one
    # ("new age tech" holds the startup trigger "new age"), and stripping it first left "tech",
    # which is IT. No trigger is itself a sector phrase (tested), so nothing else changes.
    intent = dataclasses.replace(intent, sectors=themes.parse_query(trigger_text).sectors)
    # A relative constraint ("growth", "cheap") whose words are a tilt trigger is a tilt, not a
    # one-sided numeric filter. A constraint with a number stays a constraint.
    by_phrase = {t: c.id for c in concepts.of_kind("tilt") for t in c.triggers}
    kept_constraints = []
    for c in intent.constraints:
        tid = by_phrase.get(c.source) if c.value is None else None
        if tid is None:
            kept_constraints.append(c)
        else:
            tilt_hits.append((lowered.find(c.source), tid))
    intent.constraints = kept_constraints
    intent.names = [r["symbol"] for r in named]
    intent.name_labels = [r["name"] for r in named]
    ignored: list[str] = []
    for item in intent.ignored:
        ignored.append(f"Ignored: {item['text']} ({item['why']})")

    sectors_vocab = sorted({u["sector"] for u in universe if u.get("sector")})
    filters = Filters(size=size_words)
    source = "keywords"
    sources: dict[str, str] = {}          # which of the two readers supplied each field
    tilts_from_words: list[str] = []
    for _pos, tid in sorted(tilt_hits):
        if tid not in tilts_from_words:
            tilts_from_words.append(tid)
    if len(tilts_from_words) > MAX_TILTS:
        ignored.append(f"Ignored: tilts {tilts_from_words[MAX_TILTS:]} "
                       f"(at most {MAX_TILTS} tilts combine; the first two in the text were used)")
        tilts_from_words = tilts_from_words[:MAX_TILTS]
    if tilts_from_words:
        filters.tilts, sources["tilts"] = tilts_from_words, "keywords"
    # Presets in the order the query names them (§7.2: the first-named is primary, the second adds
    # only its eligibility). `hits` is ordered by phrase length, not position, so it cannot say.
    first_at: dict[str, int] = {}
    for c, phrase in hits:
        if c.kind == "preset":
            m = re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", trigger_text)
            at = m.start() if m else len(trigger_text)
            first_at[c.id] = min(at, first_at.get(c.id, at))
    presets_from_words = sorted(first_at, key=lambda pid: (first_at[pid], pid))
    if presets_from_words:
        filters.preset, sources["preset"] = presets_from_words[0], "keywords"
        filters.secondary_presets = presets_from_words[1:2]
        ignored += [f"Ignored: {p} (a query combines at most two presets; "
                    f"{' and '.join(presets_from_words[:2])} were used)"
                    for p in presets_from_words[2:]]
    classes = list(dict.fromkeys(
        concepts.OWNERSHIP_TRIGGERS[phrase] for c, phrase in hits if c.kind == "ownership"))
    if classes:
        filters.ownership, sources["ownership"] = classes[0], "keywords"
        ignored += [f"Ignored: ownership '{o}' (the query already asked for '{classes[0]}')"
                    for o in classes[1:]]
    horizons = list(dict.fromkeys(
        c.id.split(".", 1)[1] for c, _ in hits if c.id.startswith("horizon.")))
    if horizons:
        filters.horizon, sources["horizon"] = horizons[0], "keywords"
        ignored += [f"Ignored: horizon '{h}' (the query already asked for '{horizons[0]}')"
                    for h in horizons[1:]]

    factory = _default_llm if llm_factory is _DEFAULT else llm_factory
    llm = factory() if factory is not None else None
    reader = dict(READER_OFF)
    if llm is not None and getattr(llm, "enabled", False):
        from alphadesk.config import settings

        user = (
            f"REQUEST: {text}\n"
            f"sectors: {sectors_vocab}\n"
            f"industries: {sorted(tag_vocabulary)}\n"
            f"presets: {_catalogue_ids('preset')}\n"
            f"tilts: {_catalogue_ids('tilt')}\n"
        )
        try:
            data, _ms = await llm.complete_json(
                system=QUERY_READER_SYSTEM, user=user, model=settings.chief_model,
                max_tokens=READER_MAX_TOKENS,
            )
        except Exception as exc:                 # a broken model must never block a query
            # The provider's message (URLs, status text) is logged, not shown as if it were a word
            # of the user's query; the page says only that keywords were used.
            log.warning("query reader model failed (%s); used the keyword parser", exc)
            reader = {"model": "failed", "notice": KEYWORDS_NOTICE, "detail": type(exc).__name__}
            data = None
        else:
            reader = ({"model": "used", "notice": None, "detail": None} if isinstance(data, dict)
                      else {"model": "failed", "notice": KEYWORDS_NOTICE,
                            "detail": "the model's reply was not a reading"})

        if isinstance(data, dict):
            for key in data:
                if key not in ("sectors", "industries", "size", "horizon", "preset", "tilts"):
                    ignored.append(
                        f"field '{key}' ({data[key]!r}) is not something a reading may contain")
            # Every concept must quote the query words it came from; one that cannot is dropped
            # and reported before anything else looks at it.
            def quoted(key: str, many: bool, label: str) -> list[Any]:
                return _quoted(data.get(key), many, label, text, ignored)

            sectors = _canonical(quoted("sectors", True, "sector"), sectors_vocab, "sector", ignored)
            industries = _canonical(quoted("industries", True, "industry"), list(tag_vocabulary),
                                    "industry", ignored)
            size = next(iter(quoted("size", False, "size")), None)
            if size is not None and size not in SIZES:
                ignored.append(f"size '{size}' is not a size band")
                size = None
            horizon = next(iter(quoted("horizon", False, "horizon")), None)
            if horizon is not None and horizon not in HORIZONS:
                ignored.append(f"horizon '{horizon}' is not supported")
                horizon = None
            # ANY valid field is a reading (a size alone, a horizon alone): the model may
            # understand what the keyword parser cannot ("mid tire"). Each field then takes the
            # model's value, or falls back to the words for the fields the model left empty.
            preset = next(iter(quoted("preset", False, "preset")), None)
            if preset is not None and preset not in _catalogue_ids("preset"):
                ignored.append(f"preset '{preset}' is not in the catalogue")
                preset = None
            tilts: list[str] = []
            for t in quoted("tilts", True, "tilt"):
                if t in _catalogue_ids("tilt"):
                    if t not in tilts:
                        tilts.append(t)
                else:
                    ignored.append(f"tilt '{t}' is not in the catalogue")
            if len(tilts) > 2:
                ignored.append(f"tilts {tilts[2:]} dropped: at most two tilts combine")
                tilts = tilts[:2]
            if sectors or industries or size or horizon or preset or tilts:
                source = "llm"
                filters.industries = industries
                if sectors:
                    filters.sectors, sources["sectors"] = sectors, "llm"
                if size_words:
                    # An explicit phrase in the text ("mid cap") beats the model's guess.
                    if size and size != size_words:
                        ignored.append(
                            f"the model read size '{size}' but the query says '{size_words}': "
                            "the words in the query were used (model reading overridden)")
                elif size:
                    filters.size, sources["size"] = size, "llm"
                if horizon and not horizons:
                    filters.horizon, sources["horizon"] = horizon, "llm"
                elif horizon and horizon != horizons[0]:
                    # Words in the query beat the model's guess, and the disagreement is shown.
                    ignored.append(
                        f"the model read horizon '{horizon}' but the query says '{horizons[0]}': "
                        "the words in the query were used (model reading overridden)")
                if preset and not presets_from_words:
                    filters.preset, sources["preset"] = preset, "llm"
                if tilts and not tilts_from_words:
                    filters.tilts, sources["tilts"] = tilts, "llm"

    if not filters.sectors and intent.sectors:
        filters.sectors, sources["sectors"] = list(intent.sectors), "keywords"
    if size_words:
        sources["size"] = "keywords"
    intent = dataclasses.replace(intent, sectors=[])   # sectors live in `filters` from here on
    return QueryReading(text=text, filters=filters, intent=intent, source=source,
                        ignored=ignored, sources=sources, corrections=corrections,
                        reader=reader)


# --------------------------------------------------------------------------- resolving


async def resolve_reading(
    reading: QueryReading, universe: list[dict], fundamentals: dict[str, dict],
    size_of: SizeBands | None = None, tags: dict[str, list[str]] | None = None,
    drop: frozenset[str] | set[str] = frozenset(), today: date | None = None,
) -> Eligible:
    """The real names that satisfy every filter in the reading. `drop` relaxes named filters."""
    size_of = size_of or SizeBands()
    tags = tags or {}
    f = reading.filters
    rows = list(universe)
    dropped: dict[str, int] = {}

    # Nothing understood is nothing to select. Returning the whole universe here, labelled as an
    # answer, is the worst outcome available - and leftover words used to hide it by becoming
    # (wrong) name filters.
    if not (f.sectors or f.industries or f.size or f.preset or f.ownership
            or reading.intent.names or reading.intent.constraints) and not drop:
        return Eligible(
            [], emptied_by="query",
            reason="nothing in that query could be turned into a filter "
                   "(no sector, industry, size, company or financial measure understood)")

    unchecked: list[dict] = []
    # Every filter in the order applied, with how many names went in and came out (the trace).
    steps: list[dict] = []

    def step(name: str, before: int, after: int, **extra) -> None:
        steps.append({"step": name, "in": before, "out": after, **extra})

    def result(symbols: list[str], emptied_by: str | None = None, reason: str = "",
               unavailable: bool = False) -> Eligible:
        return Eligible(symbols=symbols, reason=reason, emptied_by=emptied_by, dropped=dropped,
                        unchecked=unchecked, steps=steps, unavailable=unavailable)

    if (f.sectors or f.industries) and "sector" not in drop:
        wanted_industries = set(f.industries)
        before = len(rows)
        rows = [
            r for r in rows
            if r.get("sector") in f.sectors or (wanted_industries & set(tags.get(r["symbol"], [])))
        ]
        dropped["sector"] = before - len(rows)
        step("filter.sector", before, len(rows))
        if not rows:
            return result([], "sector", "no covered company is in that sector or industry")

    # PSU / MNC (H14). PSU rests on DIPAM's list of listed CPSEs/PFIs, plus the model's reading of
    # the company's own disclosure for PSUs DIPAM does not list (state-government companies); MNC
    # rests on the disclosure alone. The merge is data/psu_list.merge_ownership. A source that is
    # unavailable is "ownership not available", never "no PSUs"; a disclosure that does not say is
    # "not stated", never "no": those names are counted and left out, not guessed at.
    if f.ownership and "ownership" not in drop:
        label = concepts.OWNERSHIP_LABEL[f.ownership]

        def own(r):
            return fundamentals.get(r["symbol"]) or {}

        if f.ownership == "psu":
            read = [r for r in rows if own(r).get("psu_listed") is not None]
            if not read:
                return result([], "ownership", (
                    "ownership is not available: PSU means a company on DIPAM's list of listed "
                    "CPSEs/PFIs, and that list is missing, unreadable or expired - this is not "
                    "an answer of no PSUs"), unavailable=True)
        else:
            read = [r for r in rows if "ownership_model" in own(r)]
            if not read:
                return result([], "ownership", (
                    f"{f.ownership.upper()} needs each company's ownership from its own disclosure, "
                    "and none has been read (run `alphadesk tag-company-facts`)"))
        before = len(rows)
        rows = [r for r in rows if own(r).get("ownership") == f.ownership]
        dropped["ownership"] = before - len(rows)
        dropped["ownership not stated"] = sum(1 for r in read if own(r).get("ownership") is None)
        extra = ({"on_dipam": sum(1 for r in rows if own(r).get("psu_listed")),
                  "disclosure_only": sum(1 for r in rows if not own(r).get("psu_listed"))}
                 if f.ownership == "psu" else {})
        step("filter.ownership", before, len(rows), cls=f.ownership,
             not_stated=dropped["ownership not stated"], unread=before - len(read), **extra)
        if not rows:
            if f.ownership == "psu":
                return result([], "ownership", (
                    f"no company here is on DIPAM's list of listed CPSEs/PFIs or states government "
                    f"ownership in its disclosure ({len(read)} checked against the list)"))
            return result([], "ownership", (
                f"no company's disclosure states it is a {label}; "
                f"{dropped['ownership not stated']} of {len(read)} disclosures do not say either way"))

    # A preset restricted to some size bands (beginner: large and mid) applies that restriction
    # unless the query names a size itself - an explicit "small cap" is a stated request.
    # A secondary preset's rules apply too (§7.2), so each rule below reads from whichever named
    # preset carries it - primary first.
    active_presets = [c for c in (concepts.CATALOGUE.get(p) for p in [f.preset, *f.secondary_presets]
                                  if p) if c is not None]
    banded = next((c for c in active_presets if c.size_bands), None)
    implied_bands = (banded.size_bands if banded and not f.size else None)
    if implied_bands and "preset" not in drop:
        if not size_of.available:
            why = getattr(size_of, "unavailable_reason", None) or (
                "the AMFI ranking covers the whole listed market and no cut-offs are available here")
            return result([], "preset", (
                f"{banded.id.split('.', 1)[1]} needs a market-cap classification to keep "
                f"to {'/'.join(implied_bands)} caps, and none is available: {why}"))
        before = len(rows)
        rows = [r for r in rows if size_of.band_of(r["symbol"]) in implied_bands]
        dropped["preset"] = before - len(rows)
        step(f"{banded.id}.size_bands", before, len(rows), bands=list(implied_bands))
        if not rows:
            return result([], "preset", f"no covered company is a {'/'.join(implied_bands)} cap")

    # A preset limited to recent listings (startup). A company whose listing date is unknown is
    # neither old nor new: it is left out and counted, never passed on a guess.
    listed = next((c for c in active_presets if c.max_listing_years), None)
    years = listed.max_listing_years if listed else None
    if years and "preset" not in drop:
        dated = [(r, (fundamentals.get(r["symbol"]) or {}).get("listing_date")) for r in rows]
        if not any(d is not None for _, d in dated):
            return result([], "preset", (
                f"{listed.id.split('.', 1)[1]} needs each company's listing date, and the "
                "data feed does not provide one"))
        before = len(rows)
        as_of = today or date.today()
        rows = [r for r, d in dated if d is not None and new_listing.listed_within(d, as_of, years)]
        dropped["preset"] = dropped.get("preset", 0) + before - len(rows)
        dropped["listing date unknown"] = sum(1 for _, d in dated if d is None)
        step(f"{listed.id}.listed_within_{years}y", before, len(rows),
             unknown_listing_date=dropped["listing date unknown"])
        if not rows:
            return result([], "preset", f"no covered company was listed within the last {years} years")
        # The age rule (P-10), once founding years have been read: a name whose founding year is not
        # stated cannot be checked and is left out, never passed. With no founding years on file the
        # 5-year rule stands alone and the label says what it does not check.
        if any("founded_year" in (fundamentals.get(r["symbol"]) or {}) for r in rows):
            listed_on = {r["symbol"]: (fundamentals.get(r["symbol"]) or {}).get("listing_date")
                         for r in rows}
            verdicts = {r["symbol"]: new_listing.young_at_listing(
                (fundamentals.get(r["symbol"]) or {}).get("founded_year"), listed_on[r["symbol"]])
                for r in rows}
            before = len(rows)
            rows = [r for r in rows if verdicts[r["symbol"]] is True]
            reading.age_rule_applied = True
            dropped["preset"] = dropped.get("preset", 0) + before - len(rows)
            dropped["founding year not stated"] = sum(1 for v in verdicts.values() if v is None)
            dropped["older than "
                    f"{new_listing.MAX_COMPANY_AGE_AT_LISTING} years at listing"] = sum(
                1 for v in verdicts.values() if v is False)
            step(f"{listed.id}.age_at_listing_le_{new_listing.MAX_COMPANY_AGE_AT_LISTING}y",
                 before, len(rows), founding_year_not_stated=dropped["founding year not stated"])
            if not rows:
                return result([], "preset", (
                    f"no company listed within the last {years} years was at most "
                    f"{new_listing.MAX_COMPANY_AGE_AT_LISTING} years old when it listed "
                    f"({dropped['founding year not stated']} have no founding year on file)"))

    # A preset that needs a dividend record (dividend, primary or secondary; H10). Unknown history
    # is counted as "dividend history unavailable" and left out - never read as "pays nothing".
    if (any(dividend.ELIGIBILITY_RULE in c.eligibility for c in active_presets)
            and "preset" not in drop):
        records = [(r, (fundamentals.get(r["symbol"]) or {}).get("dividends")) for r in rows]
        if not any(rec is not None for _, rec in records):
            return result([], "preset", (
                "dividend needs each company's dividend history, and the data feed does not "
                "provide one"))
        before = len(rows)
        as_of = today or date.today()
        removed: dict[str, int] = {}
        kept = []
        for r, rec in records:
            verdict = dividend.dividend_check(rec, as_of)
            if verdict.status == "pass":
                kept.append(r)
            else:
                removed[dividend.category(verdict)] = removed.get(dividend.category(verdict), 0) + 1
        rows = kept
        dropped["preset"] = dropped.get("preset", 0) + before - len(rows)
        dropped[dividend.UNAVAILABLE] = removed.get(dividend.UNAVAILABLE, 0)
        step("eligibility.dividend_history", before, len(rows), removed=removed)
        if not rows:
            return result([], "preset", (
                f"no covered company paid a dividend in each of the last {dividend.ELIGIBLE_YEARS} "
                "financial years"))

    if f.size and "size" not in drop:
        if not size_of.available:
            why = getattr(size_of, "unavailable_reason", None) or (
                "the AMFI ranking covers the whole listed market and no cut-offs are available here")
            return result([], "size", (
                f"a {f.size}-cap filter needs a market-cap classification, and none is available: "
                f"{why}"))
        before = len(rows)
        rows = [r for r in rows if size_of.band_of(r["symbol"]) == f.size]
        dropped["size"] = before - len(rows)
        step("filter.size", before, len(rows))
        if not rows:
            return result([], "size", f"no covered company is classified {f.size} cap")

    intent = reading.intent
    if intent.names and "name" not in drop:
        before = len(rows)
        wanted = set(intent.names)
        rows = [r for r in rows if r["symbol"] in wanted]
        dropped["name"] = before - len(rows)
        step("filter.company", before, len(rows))
        if not rows:
            return result([], "name", "the company you named is not in that selection")

    constraints = [c for c in intent.constraints if c.describe() not in drop]
    if constraints:
        narrowed = dataclasses.replace(intent, sectors=[], names=[], constraints=constraints,
                                       unmatched=[], ignored=[])
        resolution = themes.resolve(narrowed, rows, fundamentals)
        dropped.update(resolution.dropped)
        unchecked.extend(resolution.unchecked)
        keep = set(resolution.symbols)
        running = len(rows)
        for c in constraints:
            gone = resolution.dropped.get(c.describe(), 0)
            if running == 0:
                break
            step(f"constraint.{c.field}", running, running - gone, constraint=c.describe(),
                 unchecked=sum(1 for u in resolution.unchecked if u.get("constraint") == c.describe()))
            running -= gone
        rows = [r for r in rows if r["symbol"] in keep]
        if not rows:
            worst = max(resolution.dropped, key=resolution.dropped.get) if resolution.dropped else "constraints"
            return result([], worst, resolution.reason)

    return result([r["symbol"] for r in rows])


async def closest_matches(
    reading: QueryReading, universe: list[dict], fundamentals: dict[str, dict],
    size_of: SizeBands | None = None, tags: dict[str, list[str]] | None = None,
) -> Closest | None:
    """The nearest real matches when the exact query matches nothing.

    Relaxes ONE filter at a time and keeps each relaxation that returns anything. A query
    with a single filter has nothing to relax - relaxing it would return the whole
    universe, which is the outcome this exists to avoid - so it has no closest matches.
    """
    f, intent = reading.filters, reading.intent
    active: list[str] = []
    if f.sectors or f.industries:
        active.append("sector")
    if f.size:
        active.append("size")
    if f.ownership:
        active.append("ownership")
    if intent.names:
        active.append("name")
    active += [c.describe() for c in intent.constraints]
    if len(active) < 2:
        return None

    options = []
    for name in active:
        eligible = await resolve_reading(reading, universe, fundamentals, size_of, tags,
                                         drop=frozenset({name}))
        if eligible.symbols:
            options.append({
                "dropped": name,
                "label": f"{reading.describe(without=name)} (any {name})",
                "count": len(eligible.symbols),
                "symbols": eligible.symbols[:MAX_CLOSEST_SYMBOLS],
            })
    if not options:
        return None
    options.sort(key=lambda o: o["count"])
    return Closest(emptied_by=options[0]["dropped"], options=options)
