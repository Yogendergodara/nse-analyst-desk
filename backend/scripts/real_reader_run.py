"""Read every golden query with a REAL model and record what came back, good or bad (H18, G12).

    LLM_PROVIDER=groq CHIEF_MODEL=openai/gpt-oss-120b ANALYST_MODEL=openai/gpt-oss-20b \
    FALLBACK_MODEL= python scripts/real_reader_run.py out.json [repeats] [pause_seconds]

`FALLBACK_MODEL=` (empty) switches the fallback off, so a failure is the PRIMARY model's own and
is not hidden by a second model answering instead. The circuit breaker is bypassed for the same
reason: after a few failures it would answer every later call "provider down" and the failure
rate would measure the breaker, not the model.

For each query and repeat it records: whether the model's reply was usable, the error text if
not, the plan the reader produced, the golden plan, and the concepts added / missing against it.
Nothing here tunes the reader; it only reports. Needs network and a working key.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphadesk.agents.base import get_llm  # noqa: E402
from alphadesk.config import settings  # noqa: E402
from alphadesk.services import query_reader as qr  # noqa: E402
from tests.test_golden_queries import GOLDEN, UNIVERSE, plan_of  # noqa: E402


class Recorder:
    """Wraps the real client; remembers the last call's outcome."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.enabled = inner.enabled
        self.last_error: str | None = None
        self.last_ms: int | None = None

    async def complete_json(self, **kwargs):
        self.last_error = None
        try:
            data, ms = await self.inner.complete_json(**kwargs)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            raise
        self.last_ms = ms
        return data, ms


async def main(out: str, repeats: int, pause: float, tags: list[str], universe: list[dict]) -> None:
    llm = get_llm("chief")
    llm._breaker = None
    rec = Recorder(llm)
    rows = []
    for query, golden, _ignored, pending in GOLDEN:
        for rep in range(repeats):
            reading = await qr.read_query(query, universe, llm_factory=lambda: rec,
                                          tag_vocabulary=tags)
            got = plan_of(reading)
            rows.append({
                "query": query, "repeat": rep, "pending": pending,
                "model": reading.reader["model"], "error": rec.last_error, "ms": rec.last_ms,
                "source": reading.source, "plan": sorted(got), "golden": sorted(golden),
                "added": sorted(got - golden), "missing": sorted(golden - got),
                "matches": got == golden,
                "ignored": [i if isinstance(i, str) else i.get("text") for i in reading.ignored],
                "sources": reading.sources,
            })
            await asyncio.sleep(pause)
    Path(out).write_text(json.dumps({
        "provider": settings.llm_provider, "model": settings.chief_model,
        "fallback": settings.fallback_model, "rows": rows}, indent=1), encoding="utf-8")
    used = sum(1 for r in rows if r["model"] == "used")
    print(f"{len(rows)} calls: {used} usable, {len(rows) - used} failed "
          f"({100 * (len(rows) - used) / len(rows):.0f}% failure)")
    print(f"matches golden: {sum(r['matches'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    import os

    args = sys.argv[1:]
    vocabulary: list[str] = []
    universe = UNIVERSE
    # ALPHADESK_TAGS_FILE: read with the stored industry tags (as the app does), and over the real
    # universe the tags belong to, instead of the mock one.
    if os.environ.get("ALPHADESK_TAGS_FILE"):
        from alphadesk.adapters.mock_nse import get_adapter
        from alphadesk.data.company_tags import CompanyTags

        stored = CompanyTags()
        stored.load_file(os.environ["ALPHADESK_TAGS_FILE"])
        vocabulary = stored.vocabulary()
        universe = get_adapter(settings.market_adapter, settings.universe_size).universe()
    asyncio.run(main(args[0], int(args[1]) if len(args) > 1 else 1,
                     float(args[2]) if len(args) > 2 else 2.5, vocabulary, universe))
