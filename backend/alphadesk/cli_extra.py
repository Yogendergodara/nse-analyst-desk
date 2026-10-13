"""CLI commands for the learning loop, research and MCP inspection.

Registered onto the main Typer app in cli.py.
"""

from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.config import settings

console = Console()


def register(app: typer.Typer) -> None:
    app.command()(score)
    app.command()(learn)
    app.command()(backtest)
    app.command()(research)
    app.command()(mcp)
    app.command()(nightly)
    app.command()(tag_companies)
    app.command("tag-company-facts")(tag_company_facts)
    app.command()(purge)
    app.command("erase-user")(erase_user)
    app.command("legal-hold")(legal_hold)


# --------------------------------------------------------------------- scoring


def score(window: int = 90) -> None:
    """Evaluate published recommendations against what actually happened."""
    from alphadesk.data.store import get_store
    from alphadesk.services.scoring import OutcomeScorer, summarise

    async def run() -> None:
        store = await get_store(settings.database_url)
        adapter = get_adapter(settings.market_adapter, settings.universe_size)

        scored = await OutcomeScorer(store, adapter).score_due()
        if not scored:
            console.print("[yellow]nothing due for scoring yet[/]")
            return

        summary = summarise([
            {
                "correct": o.correct, "cost_adjusted_return": o.cost_adjusted_return,
                "benchmark_return": o.benchmark_return, "r_multiple": o.r_multiple,
                "hit_target": o.hit_target, "hit_stop": o.hit_stop,
            }
            for o in scored
        ])

        t = Table(title=f"Measured accuracy ({summary['n']} outcomes)")
        t.add_column("Metric")
        t.add_column("Value", justify="right")
        for key in ("win_rate", "avg_return_after_costs", "avg_benchmark_return", "avg_alpha",
                    "avg_r_multiple", "hit_target_pct", "hit_stop_pct",
                    "cumulative_return_pct", "max_drawdown_pct"):
            t.add_row(key.replace("_", " "), str(summary[key]))
        console.print(t)
        console.print(
            "[dim]Returns are net of Indian transaction costs and stated against the "
            "index. Past performance does not indicate future results.[/]"
        )

    asyncio.run(run())


def learn(window: int = 90) -> None:
    """Recompute analyst fusion weights from measured outcomes."""
    from alphadesk.data.store import get_store
    from alphadesk.services.scoring import WeightLearner

    async def run() -> None:
        store = await get_store(settings.database_url)
        rows = await WeightLearner(store).recompute(window_days=window)
        if not rows:
            console.print("[yellow]no outcomes yet - weights stay on the prior[/]")
            return

        t = Table(title="Learned analyst weights (shrunk toward the prior)")
        for c in ["Agent", "Regime", "n", "Hit rate", "Brier", "Weight"]:
            t.add_column(c)
        for r in sorted(rows, key=lambda r: -r["weight"]):
            t.add_row(r["agent"], r["regime"], str(r["n"]),
                      f"{r['hit_rate']:.3f}", f"{r['brier']:.3f}", f"{r['weight']:.3f}")
        console.print(t)

    asyncio.run(run())


def tag_companies() -> None:
    """Tag each company's industries from its own business description (P-9).

    Run once, then only for new names: tagged companies are skipped. A tag needs a verbatim
    quote from the disclosure; without one the company is left untagged. The mock adapter
    has no descriptions, so this only does anything against a real adapter.
    """
    from alphadesk.data.company_tags import CompanyTagger, CompanyTags, tag_universe
    from alphadesk.data.store import get_store

    async def run() -> None:
        store = await get_store(settings.database_url)
        adapter = get_adapter(settings.market_adapter, settings.universe_size)
        tags = CompanyTags(store)
        await tags.load()
        symbols = [u["symbol"] for u in adapter.universe()]
        counts = await tag_universe(adapter, CompanyTagger(), tags, symbols)
        console.print(f"company tags: {counts}")

    asyncio.run(run())


def tag_company_facts(pause: float = 10.0) -> None:
    """Read each company's founding year and ownership from its own business description (P-10, H14).

    Founding years are read by code; the ownership model is asked only about descriptions that
    contain an evidence phrase, `pause` seconds apart. Companies already read are skipped.
    """
    from alphadesk.data.company_facts import CompanyFactsIndex, OwnershipReader, facts_universe
    from alphadesk.data.store import get_store

    async def run() -> None:
        store = await get_store(settings.database_url)
        adapter = get_adapter(settings.market_adapter, settings.universe_size)
        index = CompanyFactsIndex(store)
        await index.load()
        universe = adapter.universe()
        counts = await facts_universe(
            adapter, OwnershipReader(), index, [u["symbol"] for u in universe],
            names={u["symbol"]: u["name"] for u in universe}, pause=pause)
        console.print(f"company facts: {counts}")

    asyncio.run(run())


def nightly() -> None:
    """The full nightly job: score outcomes, relearn weights, write memory."""
    from alphadesk.data.retention import RetentionService
    from alphadesk.data.store import get_store
    from alphadesk.memory.writer import MemoryWriter
    from alphadesk.services.mlops_job import run_ml_pass
    from alphadesk.services.scoring import OutcomeScorer, WeightLearner

    async def run() -> None:
        store = await get_store(settings.database_url)
        adapter = get_adapter(settings.market_adapter, settings.universe_size)

        scored = await OutcomeScorer(store, adapter).score_due()
        console.print(f"scored [cyan]{len(scored)}[/] outcomes")

        weights = await WeightLearner(store).recompute()
        console.print(f"recomputed [cyan]{len(weights)}[/] weight slices")

        memory = await MemoryWriter(store).run()
        console.print(
            f"memory: [cyan]{memory['written']}[/] written, "
            f"[cyan]{memory['expired']}[/] expired"
        )
        console.print("[dim]Only this job writes memory - agents never can.[/]")

        # The learning pass: is the ranking model still working out of sample, and
        # should it be rolled back or retrained. Reads the outcomes scored above.
        ml = await run_ml_pass(store)
        console.print(
            f"ml: [cyan]{ml['rows']}[/] training rows, stage "
            f"[cyan]{ml['stage_before']}[/] -> [cyan]{ml['stage_after']}[/]; "
            f"retrain: {ml['retrain']['decision']} ({ml['retrain']['why']})"
        )
        if ml["rolled_back"]:
            console.print(f"[yellow]model rolled back:[/] {ml['rolled_back']['reason']}")

        # Retention runs last: everything above reads history, and purging
        # first would delete rows the scorer still needed.
        results = await RetentionService(store).purge(dry_run=False)
        deleted = sum(r.deleted for r in results)
        skipped = [r for r in results if r.reason and r.deleted == 0]
        console.print(f"retention: [cyan]{deleted}[/] rows purged")
        for result in skipped:
            console.print(f"  [dim]{result.table}: {result.reason}[/]")

    asyncio.run(run())


# -------------------------------------------------------------------- retention


def purge(apply: bool = False) -> None:
    """Apply the retention policy.

    Dry run unless `--apply` is passed. Deletion is not reversible and the
    default for an irreversible operation should never be "do it".
    """
    from alphadesk.data.retention import RETENTION_DAYS, RetentionService
    from alphadesk.data.store import get_store

    async def run() -> None:
        store = await get_store(settings.database_url)
        results = await RetentionService(store).purge(dry_run=not apply)

        table = Table(title="retention" + ("" if apply else " (dry run)"))
        for column in ("table", "keep days", "eligible", "deleted", "note"):
            table.add_column(column)
        for result in results:
            days = RETENTION_DAYS.get(result.table)
            table.add_row(
                result.table, "never" if days is None else str(days),
                str(result.eligible), str(result.deleted), result.reason or "",
            )
        console.print(table)

        if not apply:
            console.print("[yellow]dry run - nothing was deleted. Pass --apply.[/]")

    asyncio.run(run())


def erase_user(user_id: str, apply: bool = False) -> None:
    """Erase one account's personal data (L-6 / A-5).

    The accuracy record survives: deleting an account must not also delete the
    evidence of how the system performed.
    """
    from alphadesk.data.retention import RetentionService
    from alphadesk.data.store import get_store

    async def run() -> None:
        store = await get_store(settings.database_url)
        outcome = await RetentionService(store).erase_user(user_id, dry_run=not apply)

        if not outcome.get("erased") and outcome.get("reason"):
            console.print(f"[red]{outcome['reason']}[/]")
            return

        plan = outcome["plan"]
        console.print(Panel.fit(
            f"[bold]deleted[/]    {', '.join(plan['deleted'])}\n"
            f"[bold]anonymised[/] {', '.join(plan['anonymised'])}\n"
            f"[bold]retained[/]   {', '.join(plan['retained'])}\n"
            f"[dim]{plan['retained_because']}[/]",
            title=f"erase {user_id}" + ("" if apply else " (dry run)"),
            border_style="red" if apply else "yellow",
        ))
        if not apply:
            console.print("[yellow]dry run - nothing was deleted. Pass --apply.[/]")

    asyncio.run(run())


def legal_hold(subject: str, reason: str = "", release: bool = False) -> None:
    """Suspend purging for one subject, or `*` for everything.

    A hold outranks the retention policy: once litigation is foreseeable,
    routine deletion stops being routine.
    """
    from alphadesk.data.retention import RetentionService
    from alphadesk.data.store import get_store

    async def run() -> None:
        store = await get_store(settings.database_url)
        service = RetentionService(store)

        if release:
            released = service.release_hold(subject)
            console.print(f"released [cyan]{released}[/] hold(s) on {subject}")
            return

        if not reason:
            console.print("[red]a hold needs a reason - it is a legal record[/]")
            raise typer.Exit(1)

        hold = service.place_hold(subject, reason)
        console.print(f"[yellow]hold placed[/] on {subject}: {hold.reason}")

    asyncio.run(run())


# --------------------------------------------------------------------- backtest


def backtest(sessions: int = 150, hold: int = 10, step: int = 5) -> None:
    """Replay the deterministic funnel over history, point in time."""
    from alphadesk.services.backtest import Backtester

    adapter = get_adapter(settings.market_adapter, settings.universe_size)
    index = adapter.index_history(400)
    if len(index) < 260:
        console.print("[red]not enough history[/]")
        return

    start = index.index[max(220, len(index) - sessions)]
    end = index.index[-hold - 1]

    console.print(f"replaying [cyan]{start.date()}[/] to [cyan]{end.date()}[/]")
    with console.status("walking forward..."):
        result = Backtester(adapter, hold_sessions=hold).run(start, end, step_sessions=step)

    summary = result.summary()
    if summary.get("trades", 0) == 0:
        console.print("[yellow]no trades generated[/]")
        return

    t = Table(title="Backtest (point-in-time, net of costs)")
    t.add_column("Metric")
    t.add_column("Value", justify="right")
    for k, v in summary.items():
        t.add_row(k.replace("_", " "), str(v))
    console.print(t)
    console.print(
        "[dim]No look-ahead: every decision uses only bars that had closed, and a bar "
        "spanning both stop and target is scored as a stop.[/]"
    )

    _print_factor_ic(result.factor_ic(horizon_days=hold))


def _print_factor_ic(report: dict) -> None:
    """Was the signal predictive at all - separately from whether it paid?

    A strategy can profit on a handful of lucky names while its ranking carries
    no cross-sectional information. These two numbers disagreeing is the most
    useful thing a backtest can tell you.
    """
    if not report.get("measured"):
        console.print(f"[yellow]factor IC not measured: {report.get('reason')}[/]")
        return

    table = Table(title=f"Factor IC (rank, {report['horizon_days']}d forward)")
    table.add_column("factor")
    for column in ("IC", "ICIR", "t", "p", "periods", "survives FDR"):
        table.add_column(column, justify="right")

    for name, f in report["factors"].items():
        survives = (
            "-" if f["survives_fdr"] is None else ("yes" if f["survives_fdr"] else "no")
        )
        table.add_row(
            name, f"{f['mean_ic']:+.4f}", f"{f['icir']:+.2f}", f"{f['t_stat']:+.2f}",
            f"{f['p_value']:.3f}", str(f["n_periods"]), survives,
            style="green" if f["survives_fdr"] else None,
        )
    console.print(table)
    console.print(f"[dim]{report['note']}[/]")

    inverted = [
        n for n, f in report["factors"].items()
        if f["survives_fdr"] and f["mean_ic"] < 0
    ]
    if inverted:
        console.print(
            f"[red]significantly NEGATIVE IC: {', '.join(inverted)}[/] - the "
            "ranking is inverted on this data, not merely weak"
        )


# --------------------------------------------------------------------- research


def research(symbol: str) -> None:
    """Produce a cited research dossier for one symbol."""

    from alphadesk.agents.research import Document, ResearchAgent

    adapter = get_adapter(settings.market_adapter, settings.universe_size)
    symbol = symbol.upper()

    class _Provider:
        def fetch(self, sym: str, limit: int = 12) -> list[Document]:
            return [
                Document(
                    id=f"d{i}", title=item["headline"], source=item["source"],
                    url=f"https://nseindia.com/{sym}/{i}",
                    published_at=item["published_at"], text=item["headline"],
                )
                for i, item in enumerate(adapter.news(sym), start=1)
            ]

    dossier = asyncio.run(ResearchAgent(_Provider()).research(symbol, trigger="on_demand"))

    console.print(Panel(
        dossier.thesis or "no view formed",
        title=f"{symbol} dossier v{dossier.version} "
              f"(quality {dossier.quality_score}/100, {dossier.generated_by})",
        border_style="blue",
    ))

    for heading, items, style in (
        ("Bull case", dossier.bull_case, "green"),
        ("Bear case", dossier.bear_case, "red"),
        ("Red flags", dossier.red_flags, "yellow"),
    ):
        if items:
            console.print(f"\n[bold {style}]{heading}[/]")
            for claim in items:
                console.print(f"  - {claim}")

    if dossier.citations:
        t = Table(title="\nCitations")
        for c in ["Claim", "Source", "Tier", "Published"]:
            t.add_column(c)
        for c in dossier.citations[:10]:
            t.add_row(c.claim_path, c.source_name, str(c.tier), str(c.published_at.date()))
        console.print(t)

    if dossier.stripped_claims:
        console.print(
            f"\n[yellow]{len(dossier.stripped_claims)} uncited claim(s) stripped "
            "before storage[/]"
        )


# --------------------------------------------------------------------- mcp


def mcp(agent: str = "") -> None:
    """Show the MCP tool surface, or what one agent is permitted to reach."""
    from alphadesk.mcp_servers.registry import (
        AGENT_PERMISSIONS, SERVERS, ScopedClient, catalogue,
    )

    if agent:
        if agent not in AGENT_PERMISSIONS:
            console.print(f"[red]unknown agent[/] - try: {', '.join(AGENT_PERMISSIONS)}")
            return
        client = ScopedClient(agent)
        t = Table(title=f"Tools reachable by '{agent}'")
        for c in ["Server", "Tool", "Access"]:
            t.add_column(c)
        for server in SERVERS.values():
            for tool in server.tools.values():
                ok, _ = client.can(server.name, tool.name)
                if ok:
                    t.add_row(server.name, tool.name, "write" if tool.writes else "read")
        console.print(t)
        blocked = sorted(set(SERVERS) - client.allowed)
        console.print(f"[dim]blocked servers: {', '.join(blocked)}[/]")
        return

    t = Table(title=f"MCP surface - {len(SERVERS)} servers")
    for c in ["Server", "Tools", "Write tools", "Description"]:
        t.add_column(c)
    for entry in catalogue():
        t.add_row(
            entry["server"], str(entry["tool_count"]),
            ", ".join(entry["write_tools"]) or "-", entry["description"][:60],
        )
    console.print(t)
