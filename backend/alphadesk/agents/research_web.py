"""Source documents for research: Yahoo headlines plus the guarded web tools (G7).

Research read only Yahoo headlines, and Yahoo returns none for most NSE mid-caps (measured
2026-09-29: NAVINFLUOR, SRF and UPL all 0), so every real verdict was `unavailable`. This adds
`research.web_search` and `research.fetch_document` - the tools that already existed, with their
SSRF guard, allow-list, redirect re-validation, size cap and injection scan - and uses them and
nothing else. There is no raw HTTP here, so there is no way to bypass the guard from this module.

One search plus at most `max_tool_calls - 1` fetches per company, results cached per company so a
repeat request spends nothing, and an empty result is never cached (a transient failure retries).
A search provider that is not configured simply means Yahoo news only, said in the log.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

from alphadesk.agents.readable import readable
from alphadesk.agents.research import Document, NewsDocumentProvider

log = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 24 * 3600
MAX_DOCUMENTS = 8


class WebResearchProvider:
    def __init__(
        self, adapter, search: Callable[..., Awaitable[dict]] | None = None,
        fetch: Callable[..., Awaitable[dict]] | None = None, max_tool_calls: int | None = None,
        enabled: Callable[[], bool] | None = None, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        from alphadesk.config import settings
        from alphadesk.mcp_servers import handlers

        self.adapter = adapter
        self._search = search or handlers.web_search
        self._fetch = fetch or handlers.fetch_document
        self.max_tool_calls = max_tool_calls if max_tool_calls is not None \
            else settings.research_max_tool_calls
        self._enabled = enabled or (lambda: settings.search_enabled)
        self._clock = clock
        self._cache: dict[str, tuple[float, list[Document]]] = {}

    def search_active(self) -> bool:
        return bool(self._enabled())

    def fetch(self, symbol: str, limit: int = 12) -> list[Document]:
        """Synchronous compatibility path (the dossier agent): Yahoo news only."""
        return NewsDocumentProvider(self.adapter).fetch(symbol, limit)

    async def fetch_for(self, candidate, limit: int = MAX_DOCUMENTS) -> list[Document]:
        cached = self._cache.get(candidate.symbol)
        if cached and self._clock() - cached[0] < CACHE_TTL_SECONDS:
            return list(cached[1])

        documents: list[Document] = []
        try:
            documents += await asyncio.to_thread(
                NewsDocumentProvider(self.adapter).fetch, candidate.symbol, limit)
        except Exception as exc:
            log.warning("news for %s unavailable: %s", candidate.symbol, exc)

        if self.search_active():
            documents += await self._from_the_web(candidate)
        else:
            log.info("no search provider configured: research on %s uses Yahoo news only",
                     candidate.symbol)

        seen: set[str] = set()
        unique: list[Document] = []
        for doc in documents:
            if doc.url in seen:
                continue
            seen.add(doc.url)
            # Re-numbered across both sources so a citation "d2" points at exactly one document.
            unique.append(replace(doc, id=f"d{len(unique) + 1}"))
        unique = unique[:limit]

        if unique:                       # an empty answer may be a failure: never cache it
            self._cache[candidate.symbol] = (self._clock(), unique)
        return list(unique)

    async def _from_the_web(self, candidate) -> list[Document]:
        query = f"{candidate.name} {candidate.symbol} NSE latest results news"
        try:
            found = await self._search(query)
        except Exception as exc:         # a broken search must never fail the verdict
            log.warning("web search for %s failed: %s", candidate.symbol, exc)
            return []

        results = ((found or {}).get("data") or {}).get("results") or []
        budget = max(self.max_tool_calls - 1, 0)          # the search itself was call number one
        chosen = results[:budget]

        async def one(item: dict) -> Document | None:
            try:
                page = await self._fetch(item["url"])
            except Exception as exc:     # FetchRefused, timeouts, HTTP errors: drop that page only
                log.info("did not fetch %s: %s", item.get("url"), exc)
                return None
            data = (page or {}).get("data") or {}
            # The fetched text is raw markup for HTML pages: keep the visible text only.
            text = readable(data.get("text") or "")
            url = data.get("url") or item["url"]
            if not text.strip():
                return None
            return Document(
                id="d0", title=item.get("title") or url, source=urlparse(url).netloc or "web",
                url=url,
                # The moment it was retrieved: search results carry no publication date, and
                # inventing one would look like provenance.
                published_at=datetime.now(timezone.utc), text=text,
            )

        fetched: list[Any] = await asyncio.gather(*[one(i) for i in chosen])
        return [d for d in fetched if d is not None]
