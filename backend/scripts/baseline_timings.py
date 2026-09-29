"""Baseline timings for the main cycle, a themed cycle and the first query after a restart.

NEXT_FIXES S-0: "no claim of 'faster' without a number". Run once per adapter, each in
its own process, because "the first query after a restart" is only cold in a fresh one:

    python scripts/baseline_timings.py mock
    python scripts/baseline_timings.py yfinance      # needs network; takes minutes

The LLM is switched off (LLM_PROVIDER=none) so the numbers are the deterministic
funnel's alone and repeatable. Timings with a live model add the analysts and critic on
top and vary with the vendor - measure those separately, labelled as such.

Prints one JSON object. Writes nothing.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere
os.environ["LLM_PROVIDER"] = "none"            # before alphadesk.config is imported
adapter_name = sys.argv[1] if len(sys.argv) > 1 else "mock"
os.environ["MARKET_ADAPTER"] = adapter_name

from alphadesk.api import app as app_module          # noqa: E402
from alphadesk.services import cycle, themes as themes_mod  # noqa: E402


def _stage_summary(result) -> dict:
    return {k: round(v) for k, v in result.stage_timings_ms.items()}


async def main() -> dict:
    adapter = app_module.adapter
    universe = adapter.universe()
    out: dict = {
        "adapter": adapter.name, "universe": len(universe),
        "llm_enabled": app_module.settings.llm_enabled,
    }

    # 1. First themed query after a restart: nothing cached, the metrics walk the universe.
    t = time.perf_counter()
    metrics = await app_module._query_metrics(universe)
    out["first_query_metrics_ms"] = round((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    await app_module._query_metrics(universe)
    out["second_query_metrics_ms"] = round((time.perf_counter() - t) * 1000)

    resolution = themes_mod.understand("chemical", universe, metrics)
    out["themed_query"] = {"text": "chemical", "eligible": len(resolution.symbols)}

    # 2. Themed cycle over that sector.
    t = time.perf_counter()
    themed = await cycle.run_cycle(adapter, symbols=resolution.symbols)
    out["themed_cycle_ms"] = round((time.perf_counter() - t) * 1000)
    out["themed_stages_ms"] = _stage_summary(themed)
    out["themed_picks"] = len(themed.picks)
    out["themed_degraded"] = themed.degraded_reason

    # 3. The main cycle.
    t = time.perf_counter()
    main_run = await cycle.run_cycle(adapter)
    out["main_cycle_ms"] = round((time.perf_counter() - t) * 1000)
    out["main_stages_ms"] = _stage_summary(main_run)
    out["main_picks"] = len(main_run.picks)
    out["main_degraded"] = main_run.degraded_reason
    return out


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
