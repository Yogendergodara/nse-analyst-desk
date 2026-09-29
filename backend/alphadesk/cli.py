"""AlphaDesk CLI."""

from __future__ import annotations

import asyncio
import logging
import pathlib
import sys

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.config import settings
from alphadesk.domain.constants import market_status
from alphadesk.services.cycle import run_cycle

# Windows consoles default to cp1252, which cannot encode the box-drawing and
# arrow glyphs rich emits. Force UTF-8 rather than degrading the output.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):  # pragma: no cover - exotic terminals
            pass

app = typer.Typer(help="AlphaDesk - multi-agent NSE intelligence (advisory only)")
console = Console()


def _setup_logging() -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def cycle(horizon: str = "swing", paper: bool = True) -> None:
    """Run one full analysis cycle and print the Top 10."""
    _setup_logging()
    adapter = get_adapter(settings.market_adapter, settings.universe_size)

    console.print(
        Panel.fit(
            f"[bold]AlphaDesk[/] cycle  |  market [cyan]{market_status()}[/]  |  "
            f"mode [cyan]{'full' if settings.llm_enabled else 'algo-only'}[/]  |  "
            f"universe [cyan]{settings.universe_size}[/]",
            border_style="blue",
        )
    )

    with console.status("running four-stage funnel..."):
        result = asyncio.run(run_cycle(adapter, horizon=horizon))

    t = Table(title=f"Top {len(result.picks)} - regime {result.regime.value if result.regime else 'unmeasured'}", show_lines=False)
    for col, style in [
        ("#", "dim"), ("Symbol", "bold cyan"), ("Sector", ""), ("Action", "bold"),
        ("Conv", "magenta"), ("P(win)", ""), ("Entry", ""), ("Stop", "red"),
        ("T1", "green"), ("R:R", ""), ("Qty", ""),
    ]:
        t.add_column(col, style=style)

    for p in result.picks:
        colour = {"BUY": "green", "ACCUMULATE": "yellow", "WATCH": "dim"}.get(p.action.value, "")
        t.add_row(
            str(p.rank), p.symbol, p.sector, f"[{colour}]{p.action.value}[/]",
            f"{p.conviction:.0f}", f"{p.ml_probability:.0%}", f"{p.entry_high:.2f}",
            f"{p.stop_loss:.2f}", f"{p.target1:.2f}", f"{p.risk_reward:.2f}",
            str(p.suggested_qty),
        )
    console.print(t)

    if result.picks:
        top = result.picks[0]
        console.print(Panel(top.thesis, title=f"{top.symbol} thesis", border_style="green"))
        console.print(f"[dim]Invalidation:[/] {top.invalidation}")

    timings = "  ".join(f"{k}={v}ms" for k, v in result.stage_timings_ms.items())
    console.print(f"\n[dim]{timings}[/]")
    console.print(
        f"[dim]screened {result.screened}/{result.universe_size} -> ranked {result.ranked} -> "
        f"picks {len(result.picks)}   validator rejection rate "
        f"{result.agent_stats.get('validator_rejection_rate', 0):.1%}[/]"
    )
    if result.degraded:
        console.print(f"[yellow]degraded:[/] {result.degraded_reason}")

    if paper and result.picks:
        async def _track() -> int:
            from alphadesk.data.store import get_store
            from alphadesk.services.portfolio import PortfolioService

            st = await get_store(settings.database_url)
            svc = PortfolioService(st)
            await st.save_run(result)
            return await svc.track_picks(result.picks)

        n = asyncio.run(_track())
        console.print(f"[dim]persisted run and paper-tracked {n} position(s)[/]")

    console.print("\n[dim]Educational use only. Not investment advice.[/]")


@app.command()
def api() -> None:
    """Run the REST + WebSocket server."""
    import uvicorn

    _setup_logging()
    uvicorn.run(
        "alphadesk.api.app:app", host=settings.api_host, port=settings.api_port, reload=False
    )


@app.command()
def screen(limit: int = 20) -> None:
    """Stage 1 + 2 only - no LLM, instant. Useful for sanity-checking the engine."""
    _setup_logging()
    from alphadesk.algo import factors, ranker
    from alphadesk.compute import indicators as ind_mod
    from alphadesk.compute import patterns as pat_mod
    from alphadesk.compute import regime as regime_mod
    from alphadesk.compute import screener
    from alphadesk.adapters.universe import sector_of

    adapter = get_adapter(settings.market_adapter, settings.universe_size)
    index_df = adapter.index_history(400)
    bench = index_df["close"]

    inds, hists = {}, {}
    for u in adapter.universe():
        df = adapter.history(u["symbol"], 400)
        if len(df) < 210:
            continue
        enriched = ind_mod.compute_all(df, bench.reindex(df.index).ffill().bfill())
        hists[u["symbol"]] = enriched
        inds[u["symbol"]] = ind_mod.latest_indicator_set(u["symbol"], enriched)

    breadth = 100 * sum(1 for i in inds.values() if i.close > i.ema200) / max(len(inds), 1)
    reg, detail = regime_mod.classify(index_df, breadth, adapter.vix())
    statuses = {s: adapter.scrip_status(s) for s in inds}
    cands, rejected = screener.screen(inds, statuses, reg, limit=50)

    syms = [c.symbol for c in cands]
    fs = factors.compute({s: inds[s] for s in syms}, {s: sector_of(s) for s in syms},
                         {s: adapter.fundamentals(s) for s in syms})
    pats = {s: pat_mod.detect(hists[s]) for s in syms}
    ranked = ranker.rank(syms, inds, fs, pats, reg, limit=limit)

    console.print(f"regime [cyan]{reg.value}[/] {detail}")
    t = Table(title=f"Algorithmic ranking (no LLM) - {len(rejected)} screened out")
    for c in ["Symbol", "P(win)", "Technical", "Factor", "Patterns"]:
        t.add_column(c)
    for c in ranked:
        t.add_row(
            c.symbol, f"{c.probability:.1%}", f"{c.technical_score:+.2f}",
            f"{c.factor_composite:+.2f}", ", ".join(p.name for p in pats[c.symbol]) or "-",
        )
    console.print(t)


@app.command()
def ingest() -> None:
    """Stream quotes to stdout (the API server runs this loop internally)."""
    _setup_logging()
    adapter = get_adapter(settings.market_adapter, settings.universe_size)

    async def run() -> None:
        async for batch in adapter.stream():
            movers = sorted(batch, key=lambda q: -abs(q.change_pct))[:5]
            console.print(
                "  ".join(f"{q.symbol} {q.ltp:>9.2f} {q.change_pct:+.2f}%" for q in movers)
            )

    asyncio.run(run())


@app.command("init-db")
def init_db() -> None:
    """Apply the SQL schema. Alias for `migrate`, kept for muscle memory."""
    migrate()


@app.command()
def migrate() -> None:
    """Apply every pending migration, in order.

    Applying only 001 was the old behaviour and it left the database in a state
    that answers `SELECT 1` and fails on the first real query - which is exactly
    how a container came up healthy and then died on a missing table.
    """
    import asyncpg

    from alphadesk.data.retention import discover_migrations

    _setup_logging()
    directory = pathlib.Path(__file__).resolve().parents[1] / "db" / "migrations"
    migrations = discover_migrations(directory)

    if not migrations:
        console.print(f"[red]no migrations found in {directory}[/]")
        raise typer.Exit(1)

    async def run() -> None:
        conn = await asyncpg.connect(settings.database_url)
        try:
            # The table that records what has run has to exist before anything
            # can be recorded as having run.
            await conn.execute(
                """CREATE TABLE IF NOT EXISTS schema_migrations (
                       version TEXT PRIMARY KEY,
                       applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                       checksum TEXT
                   )"""
            )
            applied = {
                r["version"]
                for r in await conn.fetch("SELECT version FROM schema_migrations")
            }

            for migration in migrations:
                if migration.version in applied:
                    console.print(f"  [dim]{migration.version} already applied[/]")
                    continue
                await conn.execute(migration.sql)
                await conn.execute(
                    """INSERT INTO schema_migrations (version, checksum)
                       VALUES ($1, $2) ON CONFLICT (version) DO NOTHING""",
                    migration.version, migration.checksum,
                )
                console.print(f"  [green]{migration.version} applied[/]")

            console.print("[green]schema up to date[/]")
        finally:
            await conn.close()

    asyncio.run(run())


from alphadesk import cli_extra  # noqa: E402  (registers after app exists)

cli_extra.register(app)


if __name__ == "__main__":
    app()
