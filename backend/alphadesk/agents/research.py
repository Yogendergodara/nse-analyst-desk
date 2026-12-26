"""Research Agent — slow lane (spec FR-306, section 2.3.1, P2b).

Deliberately outside the 5s cycle. Deep research is multi-step and takes
30-120s; forcing it into the fast path would either blow the latency budget or
produce shallow work. Its output is a cached, versioned **dossier** that the
fast-lane analysts read for free.

Open-ended source material is exactly where a model is most likely to invent
things, so the guardrail is strict and mechanical: **every claim carries a
citation, and an uncited claim is stripped before storage** (FR-317). Sources
are tiered (FR-318) and each dossier gets a quality score (FR-319) that
down-weights thin work.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Protocol

from alphadesk.agents.contracts import register_prompt

log = logging.getLogger(__name__)

DEFAULT_TTL_DAYS = 30
MAX_TOOL_CALLS = 25          # FR-321 budget caps
MAX_TOKENS = 60_000
MAX_WALL_CLOCK_S = 120


# --------------------------------------------------------------------- sources


class SourceTier:
    FILING = 1          # exchange filings, annual reports, concall transcripts
    MEDIA = 2           # established financial media
    OTHER = 3           # blogs, forums, aggregators


TIER_BY_SOURCE = {
    "nse announcements": SourceTier.FILING,
    "bse filings": SourceTier.FILING,
    "annual report": SourceTier.FILING,
    "concall transcript": SourceTier.FILING,
    "investor presentation": SourceTier.FILING,
    "reuters": SourceTier.MEDIA,
    "bloomberg": SourceTier.MEDIA,
    "economic times": SourceTier.MEDIA,
    "mint": SourceTier.MEDIA,
    "moneycontrol": SourceTier.MEDIA,
}


def tier_of(source: str) -> int:
    return TIER_BY_SOURCE.get((source or "").strip().lower(), SourceTier.OTHER)


@dataclass
class Document:
    id: str
    title: str
    source: str
    url: str
    published_at: datetime
    text: str

    @property
    def tier(self) -> int:
        return tier_of(self.source)


class NewsDocumentProvider:
    """Source documents from the market adapter's news feed.

    A citation with no real, clickable source is worse than no citation - it looks
    verifiable and is not - so an item without a URL is dropped rather than given one.
    """

    def __init__(self, adapter) -> None:
        self.adapter = adapter

    def fetch(self, symbol: str, limit: int = 12) -> list[Document]:
        items = [i for i in self.adapter.news(symbol) if i.get("url")][:limit]
        return [
            Document(id=f"d{n}", title=i["headline"], source=i["source"], url=i["url"],
                     published_at=i["published_at"], text=i["headline"])
            for n, i in enumerate(items, start=1)
        ]


class DocumentProvider(Protocol):
    """The `research` MCP server implements this: filings, transcripts, news."""

    def fetch(self, symbol: str, limit: int = 12) -> list[Document]: ...


@dataclass
class Citation:
    claim_path: str
    doc_id: str
    source_name: str
    source_url: str
    published_at: datetime
    tier: int
    excerpt: str = ""


@dataclass
class Dossier:
    symbol: str
    version: int
    generated_at: datetime
    expires_at: datetime
    trigger: str
    thesis: str = ""
    business_model: str = ""
    moat_rating: int = 0
    management_guidance: str = ""
    industry_outlook: str = ""
    bull_case: list[str] = field(default_factory=list)
    bear_case: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    quality_score: float = 0.0
    stripped_claims: list[str] = field(default_factory=list)
    tool_calls: int = 0
    generated_by: str = "algo"

    @property
    def is_stale(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at

    @property
    def claim_count(self) -> int:
        return len(self.bull_case) + len(self.bear_case) + len(self.red_flags)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "version": self.version,
            "generated_at": self.generated_at.isoformat(),
            "expires_at": self.expires_at.isoformat(), "trigger": self.trigger,
            "thesis": self.thesis, "business_model": self.business_model,
            "moat_rating": self.moat_rating,
            "management_guidance": self.management_guidance,
            "industry_outlook": self.industry_outlook,
            "bull_case": self.bull_case, "bear_case": self.bear_case,
            "red_flags": self.red_flags, "quality_score": self.quality_score,
            "stripped_claims": self.stripped_claims, "generated_by": self.generated_by,
            "citations": [
                {
                    "claim_path": c.claim_path, "source_name": c.source_name,
                    "source_url": c.source_url, "tier": c.tier,
                    "published_at": c.published_at.isoformat(),
                }
                for c in self.citations
            ],
        }


# --------------------------------------------------------------------- guards


def enforce_citations(
    claims: list[dict], documents: dict[str, Document], prefix: str
) -> tuple[list[str], list[Citation], list[str]]:
    """FR-317: keep only claims that cite a real document.

    Returns (kept_texts, citations, stripped_texts). This runs on model output
    before anything is stored, which is what keeps open-ended research from
    becoming a hallucination surface.
    """
    kept: list[str] = []
    citations: list[Citation] = []
    stripped: list[str] = []

    for i, item in enumerate(claims):
        text = str(item.get("claim", "")).strip()
        if not text:
            continue

        doc_ids = [d for d in item.get("cites", []) if d in documents]
        if not doc_ids:
            stripped.append(text)
            continue

        kept.append(text)
        for doc_id in doc_ids:
            doc = documents[doc_id]
            citations.append(
                Citation(
                    claim_path=f"{prefix}[{len(kept) - 1}]", doc_id=doc.id,
                    source_name=doc.source, source_url=doc.url,
                    published_at=doc.published_at, tier=doc.tier,
                    excerpt=doc.text[:180],
                )
            )
    return kept, citations, stripped


def quality_score(dossier: Dossier, documents: list[Document], now: datetime | None = None) -> float:
    """FR-319: coverage, citation density, source tier and recency, 0-100."""
    now = now or datetime.now(timezone.utc)

    sections = [
        bool(dossier.thesis), bool(dossier.business_model), bool(dossier.management_guidance),
        bool(dossier.industry_outlook), bool(dossier.bull_case), bool(dossier.bear_case),
    ]
    coverage = sum(sections) / len(sections)

    density = min(1.0, len(dossier.citations) / max(dossier.claim_count, 1))

    if dossier.citations:
        tiers = [c.tier for c in dossier.citations]
        tier_quality = sum(1.0 if t == 1 else 0.6 if t == 2 else 0.25 for t in tiers) / len(tiers)
    else:
        tier_quality = 0.0

    if documents:
        ages = [(now - d.published_at).days for d in documents]
        recency = max(0.0, 1.0 - (sum(ages) / len(ages)) / 365)
    else:
        recency = 0.0

    score = 100 * (0.35 * coverage + 0.30 * density + 0.25 * tier_quality + 0.10 * recency)
    return round(score, 1)


# --------------------------------------------------------------------- agent


class ResearchAgent:
    def __init__(self, provider: DocumentProvider, store=None) -> None:
        self.provider = provider
        self.store = store
        self._versions: dict[str, int] = {}

    async def research(self, symbol: str, trigger: str = "on_demand") -> Dossier:
        now = datetime.now(timezone.utc)
        documents = self.provider.fetch(symbol)[:MAX_TOOL_CALLS]
        by_id = {d.id: d for d in documents}

        version = self._versions.get(symbol, 0) + 1
        self._versions[symbol] = version

        dossier = Dossier(
            symbol=symbol, version=version, generated_at=now,
            expires_at=now + timedelta(days=DEFAULT_TTL_DAYS), trigger=trigger,
            tool_calls=len(documents),
        )

        if not documents:
            dossier.thesis = "No source material available; no view formed."
            dossier.quality_score = 0.0
            return dossier

        raw = await self._draft(symbol, documents)
        dossier.generated_by = raw.pop("_source", "algo")

        dossier.thesis = str(raw.get("thesis", ""))
        dossier.business_model = str(raw.get("business_model", ""))
        dossier.management_guidance = str(raw.get("management_guidance", ""))
        dossier.industry_outlook = str(raw.get("industry_outlook", ""))
        dossier.moat_rating = int(max(0, min(5, raw.get("moat_rating", 0))))

        for key, prefix in (("bull_case", "bull_case"), ("bear_case", "bear_case"),
                            ("red_flags", "red_flags")):
            kept, cites, stripped = enforce_citations(raw.get(key, []), by_id, prefix)
            setattr(dossier, key, kept)
            dossier.citations.extend(cites)
            dossier.stripped_claims.extend(stripped)

        dossier.quality_score = quality_score(dossier, documents, now)

        if dossier.stripped_claims:
            log.warning(
                "research on %s: stripped %d uncited claim(s)",
                symbol, len(dossier.stripped_claims),
            )
        return dossier

    # ------------------------------------------------------------------ drafting

    async def _draft(self, symbol: str, documents: list[Document]) -> dict:
        from alphadesk.agents.base import LLMUnavailable, get_llm

        llm = get_llm("chief")
        if not llm.enabled:
            return self._algo_draft(symbol, documents)

        from alphadesk.config import settings

        corpus = "\n\n".join(
            f"[{d.id}] ({d.source}, tier {d.tier}, {d.published_at.date()}) "
            f"{d.title}\n{d.text[:1200]}"
            for d in documents
        )
        try:
            data, _ = await llm.complete_json(
                system=RESEARCH_SYSTEM, user=f"SYMBOL: {symbol}\n\nDOCUMENTS:\n{corpus}",
                model=settings.chief_model, max_tokens=2500, timeout=MAX_WALL_CLOCK_S,
            )
            data["_source"] = "llm"
            return data
        except (LLMUnavailable, ValueError, KeyError) as exc:
            log.info("research on %s fell back to algo: %s", symbol, exc)
            return self._algo_draft(symbol, documents)

    @staticmethod
    def _algo_draft(symbol: str, documents: list[Document]) -> dict:
        """Deterministic extraction so a dossier always exists, LLM or not.

        Keyword-driven and modest by design — it summarises what the documents
        say rather than pretending to judgement it cannot have.
        """
        positive = ("beat", "growth", "expansion", "order win", "guides", "record",
                    "upgrade", "margin expansion", "capex")
        negative = ("miss", "decline", "downgrade", "litigation", "notice", "pledge",
                    "resignation", "fraud", "default", "probe")

        bull, bear, flags = [], [], []
        for d in documents:
            haystack = f"{d.title} {d.text}".lower()
            if any(w in haystack for w in positive):
                bull.append({"claim": d.title.strip(), "cites": [d.id]})
            if any(w in haystack for w in negative):
                bear.append({"claim": d.title.strip(), "cites": [d.id]})
            if any(w in haystack for w in ("pledge", "fraud", "probe", "default", "resignation")):
                flags.append({"claim": f"Governance concern: {d.title.strip()}", "cites": [d.id]})

        tier1 = sum(1 for d in documents if d.tier == SourceTier.FILING)
        return {
            "_source": "algo",
            "thesis": (
                f"{symbol}: {len(bull)} supportive and {len(bear)} adverse items across "
                f"{len(documents)} documents ({tier1} from filings). "
                "Deterministic extraction - no qualitative judgement applied."
            ),
            "business_model": "",
            "management_guidance": next(
                (d.title for d in documents if "guid" in d.title.lower()), ""
            ),
            "industry_outlook": "",
            "moat_rating": 0,
            "bull_case": bull[:6],
            "bear_case": bear[:6],
            "red_flags": flags[:4],
        }


RESEARCH_SYSTEM = """You are an equity research analyst covering NSE-listed companies.

You are given DOCUMENTS, each with an id like [d3]. Build a research dossier.

ABSOLUTE RULES:
1. Every claim in bull_case, bear_case and red_flags MUST cite the document ids
   it rests on. An uncited claim will be deleted before storage, so it is wasted
   work.
2. Never state a fact that is not in the documents. Do not use outside knowledge
   about this company.
3. Prefer filings and transcripts over media commentary when they disagree.
4. If the documents do not support a view, say so and leave the section empty.
   An honest gap is more useful than a confident guess.

Return ONE JSON object:
{"thesis": "...", "business_model": "...", "management_guidance": "...",
 "industry_outlook": "...", "moat_rating": 0-5,
 "bull_case": [{"claim": "...", "cites": ["d1"]}],
 "bear_case": [{"claim": "...", "cites": ["d2"]}],
 "red_flags": [{"claim": "...", "cites": ["d3"]}]}"""

register_prompt("research", RESEARCH_SYSTEM)     # AG-3


# --------------------------------------------------------------------- diffing


def diff_dossiers(old: Dossier, new: Dossier) -> dict:
    """FR-320: what changed since last quarter, as a first-class view."""
    def _delta(a: list[str], b: list[str]) -> dict:
        sa, sb = set(a), set(b)
        return {"added": sorted(sb - sa), "removed": sorted(sa - sb)}

    return {
        "symbol": new.symbol,
        "from_version": old.version,
        "to_version": new.version,
        "bull_case": _delta(old.bull_case, new.bull_case),
        "bear_case": _delta(old.bear_case, new.bear_case),
        "red_flags": _delta(old.red_flags, new.red_flags),
        "moat_rating": {"from": old.moat_rating, "to": new.moat_rating},
        "quality_score": {"from": old.quality_score, "to": new.quality_score},
        "material": bool(
            set(new.red_flags) - set(old.red_flags)
            or abs(new.moat_rating - old.moat_rating) >= 2
        ),
    }


def content_hash(dossier: Dossier) -> str:
    return hashlib.sha1(
        json.dumps(
            {"b": dossier.bull_case, "r": dossier.bear_case, "f": dossier.red_flags},
            sort_keys=True,
        ).encode(),
        usedforsecurity=False,
    ).hexdigest()[:16]
