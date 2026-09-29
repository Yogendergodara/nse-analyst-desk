"""Times the three per-symbol fetch groups of cycle stage 2 on one adapter (NEXT_FIXES S-3).

    python scripts/stage2_fetch_timings.py yfinance [N]

Same order as `services/cycle.py` (fundamentals, financials, then earnings), the first
N symbols of the universe, in a fresh process so nothing is cached. `earnings_mode`
is `sequential` (the old loop) or `concurrent` (current code path) - set by argv[3].
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["LLM_PROVIDER"] = "none"
os.environ["MARKET_ADAPTER"] = sys.argv[1] if len(sys.argv) > 1 else "mock"

from alphadesk.api import app as app_module  # noqa: E402
from alphadesk.services import cycle  # noqa: E402


async def main() -> dict:
    adapter = app_module.adapter
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    mode = sys.argv[3] if len(sys.argv) > 3 else "concurrent"
    symbols = [u["symbol"] for u in adapter.universe()][:n]
    out = {"adapter": adapter.name, "symbols": len(symbols), "earnings_mode": mode}

    t = time.perf_counter()
    await asyncio.gather(*[asyncio.to_thread(adapter.fundamentals, s) for s in symbols])
    out["fundamentals_s"] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    await asyncio.gather(*[asyncio.to_thread(adapter.financials, s) for s in symbols])
    out["financials_s"] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    if mode == "sequential":
        for s in symbols:
            try:
                adapter.earnings(s)
            except Exception:
                pass
    else:
        await cycle.fetch_earnings(adapter, symbols)
    out["earnings_s"] = round(time.perf_counter() - t, 2)
    return out


print(json.dumps(asyncio.run(main())))
