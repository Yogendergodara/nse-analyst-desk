"""Tag the real universe with the real model, paced for a free tier, and save a reviewable file.

    LLM_PROVIDER=groq CHIEF_MODEL=openai/gpt-oss-120b FALLBACK_MODEL= \
    python scripts/tag_companies_run.py ../docs/evidence/company_tags.json [pause_seconds]

Calls start `pause` seconds apart (default 9: Groq's free tier allows 8,000 tokens a minute on
gpt-oss-120b and a tagging call is about 1,000). A second pass retries the names whose call failed;
names the model answered but whose quote was not verbatim stay untagged, with the reason recorded.
Tagged companies are skipped, so rerunning continues where it stopped.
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
from alphadesk.data.company_tags import CompanyTagger, CompanyTags, tag_universe  # noqa: E402


class SavingTags(CompanyTags):
    """Writes the file after every tag, so a run that dies loses at most the call in flight."""

    def __init__(self, out: Path) -> None:
        super().__init__(None)
        self.out = out

    async def save(self, tag) -> None:
        await super().save(tag)
        self.dump(self.out)


async def main(out: Path, pause: float) -> None:
    from alphadesk.agents.base import get_llm

    get_llm("chief")._breaker = None     # pacing meets the limit; an open breaker would only stall the run
    adapter = get_adapter(settings.market_adapter, settings.universe_size)
    universe = adapter.universe()
    names = {u["symbol"]: u["name"] for u in universe}
    symbols = [u["symbol"] for u in universe]
    tags = SavingTags(out)
    if out.exists():
        print("resuming from", tags.load_file(out), "existing tags")
    reasons: dict[str, str] = {}
    started = time.time()
    for attempt in (1, 2):
        counts = await tag_universe(adapter, CompanyTagger(), tags, symbols, concurrency=1,
                                    pause=pause, names=names, reasons=reasons)
        tags.dump(out)
        print(f"pass {attempt}: {counts} ({time.time() - started:.0f}s elapsed)", flush=True)
        if not any(r.startswith("tagging call failed") for r in reasons.values()):
            break
        reasons = {s: r for s, r in reasons.items() if not r.startswith("tagging call failed")}
    out.with_suffix(".untagged.json").write_text(
        json.dumps(reasons, indent=1, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".meta.json").write_text(json.dumps({
        "provider": settings.llm_provider, "model": settings.chief_model,
        "run_finished": time.strftime("%Y-%m-%d %H:%M:%S"), "universe": len(symbols),
        "tagged": len(tags._by_symbol), "pause_seconds": pause}, indent=1), encoding="utf-8")
    print(f"tagged {len(tags._by_symbol)} of {len(symbols)}; untagged reasons: "
          f"{len(reasons)} recorded in {out.with_suffix('.untagged.json').name}")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 9.0))
