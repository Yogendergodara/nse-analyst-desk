"""Company industry tags, read once from the company's own disclosure (P-9).

Sector labels are too coarse ("Materials" holds many chemical makers). An LLM reads each
company's business description once and tags its industries. A tag is accepted only if
the model quotes the disclosure verbatim: no quote in the text, no tag. Tags are stored
and reviewable, so answering a query is a lookup, never a model call, and the same query
gives the same answer tomorrow.

Not verified against a real model: whether real tags are accurate.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from alphadesk.agents.contracts import register_prompt

log = logging.getLogger(__name__)

MAX_TAGS = 5
MAX_TAG_LENGTH = 40
MIN_QUOTE_CHARS = 20
# A reasoning model spends part of the budget thinking before it writes the JSON. gpt-oss-20b on
# a company with several businesses (banks, conglomerates) spent all 1,500 tokens thinking and
# returned nothing (19 of 40 calls, 2026-10-13); at the old 250 it was cut off mid-object.
TAGGER_MAX_TOKENS = 4000

TAGGER_SYSTEM = """You tag a company's industries from its own business description.

Tag the industries the company ITSELF operates in: what it makes, sells or provides. Do NOT tag
the industries of its customers or the sectors it serves ("IT services for banks, retailers and
carmakers" is an IT-services company, not a bank, retailer or carmaker). Put its main business
first, and make the quote the passage that states that main business.

Reply with ONE JSON object:
{"tags": ["specialty chemicals", "agrochemicals"], "quote": "<a sentence or phrase copied
EXACTLY from the description that supports the tags>"}

Rules: use only what the description says; lowercase, plain-English industry names; at
most 5 tags; the quote must be copied word for word - a quote that is not in the
description will be rejected and the company left untagged."""

register_prompt("company_tagger", TAGGER_SYSTEM)


@dataclass
class CompanyTag:
    symbol: str
    tags: list[str]
    quote: str
    source: str = "business_summary"
    tagged_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class TagResult:
    tag: CompanyTag | None
    reason: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class CompanyTagger:
    def __init__(self, llm_factory: Callable[[], Any] | None = None) -> None:
        self._factory = llm_factory

    def _llm(self):
        if self._factory is not None:
            return self._factory()
        from alphadesk.agents.base import get_llm

        return get_llm("chief")

    async def tag(self, symbol: str, name: str, description: str | None) -> TagResult:
        from alphadesk.config import settings

        if not description or not description.strip():
            return TagResult(None, "no business description available")
        llm = self._llm()
        if not getattr(llm, "enabled", False):
            return TagResult(None, "tagging model is off")
        try:
            data, _ms = await llm.complete_json(
                system=TAGGER_SYSTEM, user=f"COMPANY: {name}\nDESCRIPTION: {description}",
                model=settings.chief_model, max_tokens=TAGGER_MAX_TOKENS, reasoning_effort="low",
            )
        except Exception as exc:
            return TagResult(None, f"tagging call failed: {exc}")

        if not isinstance(data, dict):
            return TagResult(None, "the tagging reply could not be read")

        quote = str(data.get("quote") or "").strip()
        if len(quote) < MIN_QUOTE_CHARS or _norm(quote) not in _norm(description):
            return TagResult(None, "the quote is not a verbatim passage of the disclosure")

        tags: list[str] = []
        for raw in data.get("tags") or []:
            if isinstance(raw, str):
                tag = raw.strip().lower()
                if tag and len(tag) <= MAX_TAG_LENGTH and tag not in tags:
                    tags.append(tag)
        if not tags:
            return TagResult(None, "no usable tags in the reply")

        return TagResult(CompanyTag(symbol=symbol, tags=tags[:MAX_TAGS], quote=quote))


class CompanyTags:
    """The stored tags, indexed for lookup. Rehydrated at startup; degrades to empty."""

    def __init__(self, store=None) -> None:
        self.store = store
        self._by_symbol: dict[str, CompanyTag] = {}

    async def load(self) -> int:
        if self.store is None:
            return 0
        try:
            rows = await self.store.get_company_tags()
        except Exception as exc:
            log.warning("could not load company tags (%s)", exc)
            return 0
        self._by_symbol = {
            r["symbol"]: CompanyTag(r["symbol"], list(r["tags"]), r["quote"],
                                    r.get("source", "business_summary"),
                                    str(r.get("tagged_at", "")))
            for r in rows
        }
        return len(self._by_symbol)

    async def save(self, tag: CompanyTag) -> None:
        self._by_symbol[tag.symbol] = tag
        if self.store is not None:
            try:
                await self.store.save_company_tag({
                    "symbol": tag.symbol, "tags": tag.tags, "quote": tag.quote,
                    "source": tag.source, "tagged_at": tag.tagged_at,
                })
            except Exception as exc:
                log.warning("could not persist tags for %s (%s)", tag.symbol, exc)

    def has(self, symbol: str) -> bool:
        return symbol in self._by_symbol

    def dump(self, path) -> int:
        """Write every tag, with its quote, to a JSON file a person can review. For a machine with
        no Postgres, where the in-process store would lose the tags when the process ends."""
        import json
        from dataclasses import asdict
        from pathlib import Path

        rows = [asdict(t) for _, t in sorted(self._by_symbol.items())]
        Path(path).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        return len(rows)

    def load_file(self, path) -> int:
        """The inverse of `dump`. A missing or unreadable file loads nothing."""
        import json
        from pathlib import Path

        try:
            rows = json.loads(Path(path).read_text(encoding="utf-8"))
            self._by_symbol = {r["symbol"]: CompanyTag(**r) for r in rows}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("could not load company tags from %s (%s)", path, exc)
            return 0
        return len(self._by_symbol)

    def tags_for(self, symbol: str) -> list[str]:
        tag = self._by_symbol.get(symbol)
        return list(tag.tags) if tag else []

    def index(self) -> dict[str, list[str]]:
        return {s: list(t.tags) for s, t in self._by_symbol.items()}

    def vocabulary(self) -> list[str]:
        return sorted({t for tag in self._by_symbol.values() for t in tag.tags})


async def tag_universe(adapter, tagger: CompanyTagger, tags: CompanyTags,
                       symbols: list[str], concurrency: int = 4, pause: float = 0.0,
                       names: dict[str, str] | None = None,
                       reasons: dict[str, str] | None = None) -> dict[str, int]:
    """Tag every symbol not already tagged. One bad symbol costs only itself.

    `pause` (seconds) is held after each model call while its slot is taken, so with
    `concurrency=1` calls start at least `pause` apart: a free-tier token-per-minute limit is
    met by pacing, not by retrying into the limit. `reasons` collects why a name was left
    untagged, by symbol, so a run can be reviewed afterwards."""
    counts = {"tagged": 0, "skipped_existing": 0, "no_description": 0, "rejected": 0, "failed": 0}
    gate = asyncio.Semaphore(concurrency)

    async def one(symbol: str) -> None:
        if tags.has(symbol):
            counts["skipped_existing"] += 1
            return
        async with gate:
            try:
                description = await asyncio.to_thread(adapter.business_summary, symbol)
            except Exception as exc:
                log.warning("no business summary for %s: %s", symbol, exc)
                counts["failed"] += 1
                return
            if not description:
                counts["no_description"] += 1
                return
            result = await tagger.tag(symbol, (names or {}).get(symbol, symbol), description)
            if pause:
                await asyncio.sleep(pause)
        if result.tag is None:
            counts["rejected"] += 1
            if reasons is not None:
                reasons[symbol] = result.reason
            log.info("did not tag %s: %s", symbol, result.reason)
            return
        await tags.save(result.tag)
        counts["tagged"] += 1

    await asyncio.gather(*[one(s) for s in symbols])
    return counts
