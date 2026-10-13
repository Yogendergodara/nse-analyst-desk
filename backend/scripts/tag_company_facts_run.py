"""Read founding years and ownership for the real universe, paced, and save a reviewable file.

    LLM_PROVIDER=groq CHIEF_MODEL=openai/gpt-oss-20b FALLBACK_MODEL= \
    python scripts/tag_company_facts_run.py ../docs/evidence/company_facts.json [pause_seconds]

Founding years are read by code for every company with a business summary. The ownership model is
asked only about summaries that contain an evidence phrase, one call at a time, `pause` seconds
apart. Companies already in the file are skipped, so a rerun asks again only where a call failed.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphadesk.adapters.mock_nse import get_adapter  # noqa: E402
from alphadesk.config import settings  # noqa: E402
from alphadesk.data.company_facts import CompanyFactsIndex, OwnershipReader, facts_universe  # noqa: E402


class SavingFacts(CompanyFactsIndex):
    """Writes the file after every company, so a run that dies loses at most the call in flight."""

    def __init__(self, out: Path) -> None:
        super().__init__(None)
        self.out = out

    async def save(self, facts) -> None:
        await super().save(facts)
        self.dump(self.out)


async def main(out: Path, pause: float) -> None:
    from alphadesk.agents.base import get_llm

    get_llm("chief")._breaker = None
    adapter = get_adapter(settings.market_adapter, settings.universe_size)
    universe = adapter.universe()
    names = {u["symbol"]: u["name"] for u in universe}
    symbols = [u["symbol"] for u in universe]
    index = SavingFacts(out)
    if out.exists():
        print("resuming from", index.load_file(out), "existing facts")
    reasons: dict[str, str] = {}
    started = time.time()
    for attempt in (1, 2):
        counts = await facts_universe(adapter, OwnershipReader(), index, symbols, names=names,
                                      pause=pause, reasons=reasons)
        print(f"pass {attempt}: {counts} ({time.time() - started:.0f}s elapsed)", flush=True)
        if not counts["ownership_failed"]:
            break
        reasons = {s: r for s, r in reasons.items() if not r.startswith("ownership call failed")}
    out.with_suffix(".reasons.json").write_text(
        json.dumps(reasons, indent=1, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".meta.json").write_text(json.dumps({
        "provider": settings.llm_provider, "model": settings.chief_model,
        "run_finished": time.strftime("%Y-%m-%d %H:%M:%S"), "universe": len(symbols),
        "facts": len(index), "pause_seconds": pause}, indent=1), encoding="utf-8")
    owners = [f for f in index._by_symbol.values() if f.ownership]
    print(f"facts for {len(index)} of {len(symbols)}; founding year {sum(1 for f in index._by_symbol.values() if f.founded_year)}; "
          f"ownership stated {len(owners)} (psu {sum(f.ownership == 'psu' for f in owners)}, "
          f"mnc {sum(f.ownership == 'mnc' for f in owners)})")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 10.0))
