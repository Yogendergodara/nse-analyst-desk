"""Nothing ships that nothing calls.

This exists because of a specific failure: eleven modules were written, unit
tested, and reported as "implemented" while being imported by nothing. They were
correct code that never ran — including two security controls and one
correctness fix that had all been reported as closed.

Unit tests cannot catch that. They import the module themselves, so they pass
whether or not the product uses it.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "alphadesk"

# Modules whose whole purpose is to be called by the running system. Each was
# unwired at some point; each is listed with what would silently stop working.
LOAD_BEARING = {
    "services/execution.py": "gap-through-stop fills - backtest returns are fiction without it",
    "algo/publication.py": "the gates and kill switch every recommendation passes",
    "algo/forensics.py": "accounting screens that veto a company cooking its books",
    "algo/gbdt.py": "the ranking model - without it stage 2 is logistic only",
    "api/contracts.py": "rate limits, idempotency, versioning",
    "api/ws_protocol.py": "WebSocket authentication - unwired, the socket is anonymous",
    "tracing.py": "per-stage latency attribution",
    "data/corporate_actions.py": "split and bonus adjustment - unwired, a 1:1 bonus reads as -50%",
    "data/lifecycle.py": "suspended and delisted symbols must not be recommended",
    "data/ingest_quality.py": "tick validation - unwired, a zero price reaches the indicators",
    "data/retention.py": "the retention policy and right-to-erasure",
    "services/mlops_job.py": "drift detection, rollback and retrain - unwired, the model is never evaluated or refreshed",
    "algo/mlops.py": "the model stage ladder and drift logic",
    "services/filtered_top.py": "the research loop with backfill - unwired, a filtered query has no research or replacement",
    "services/query_reader.py": "reads the query into validated filters and resolves them on the real universe",
    "algo/profiles.py": "profile scoring - unwired, every query is ordered by the technical score and a profile changes nothing",
    "services/fuzzy.py": "typo and plural tolerance - unwired, 'mid tire' and 'pharama' are ignored words again",
    "algo/new_listing.py": "the startup profile and its features - unwired, a query for recent listings is ranked like any other stock",
    "algo/dividend.py": "the dividend preset - unwired, a dividend query lists non-payers and names whose record is unknown, ranked like any other stock",
    "algo/presets.py": "preset eligibility - unwired, a beginner query lists volatile, illiquid and unverifiable names as safe",
    "algo/technical_tilts.py": "contrarian / breakout features - unwired, an 'oversold' or 'breakout' query reads the tilt and then cannot rank a single name",
    "algo/turnaround.py": "turnaround eligibility and profile - unwired, a 'turnaround' query lists companies whose accounts never turned",
    "algo/size_profiles.py":"size-band profiles and the small-cap junk gate - unwired, a small cap with unverifiable books is shown as safe",
    "algo/qmj.py": "quality-minus-junk - unwired, small-cap and beginner quality is the generic sleeve again",
    "algo/vol_scaled_momentum.py": "momentum weight scaled by momentum's own volatility - unwired, rule 8 has no input again",
    "algo/residual_momentum.py": "residual vs plain momentum in the backtest IC - unwired, nobody can tell whether it should replace plain momentum",
    "services/query_router.py": "the deterministic router - unwired, no query is routed to a profile, gate or refusal",
    "domain/concepts.py": "the concept catalogue - unwired, the reader has no vocabulary to validate a model against",
    "agents/research_verdict.py": "cited approve/flag/reject - unwired, research cannot remove or flag a name",
    "data/company_tags.py": "industry tags read from company disclosures",
    "data/company_facts.py": "founding year and PSU/MNC ownership read from company disclosures",
    "data/psu_list.py": "DIPAM's list of listed CPSEs/PFIs - what a PSU query rests on",
    "services/research_effect.py": "measures whether research helped - unwired, nobody would know",
    "algo/ic.py": "IC with Benjamini-Hochberg, incl. Stage 6 per profile - unwired, no profile is ever tested against what followed",
    "api/filtered_routes.py": "the filtered Top 10 endpoint",
    "services/replay.py": "the decision audit trail - unwired, no decision is stored or replayable",
    "agents/contracts.py": "prompt registry, schema migration, circuit breaker, memory provenance",
    "api/decision_routes.py": "the replay endpoint - unwired, stored decisions cannot be read back",
    "algo/signals.py": (
        "the persistence gate on every EXIT and ADD - without it the verdict "
        "reads levels only, and sells every dip that would have recovered"
    ),
}


def _module_path(relative: str) -> str:
    return "alphadesk." + relative.removesuffix(".py").replace("/", ".")


def _imports(path: pathlib.Path) -> set[str]:
    """Every alphadesk module this file imports, however it was spelled."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return set()

    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            # `from alphadesk.algo import publication`
            found.update(f"{node.module}.{a.name}" for a in node.names)
    return {name for name in found if name.startswith("alphadesk")}


@pytest.fixture(scope="module")
def import_graph() -> dict[str, set[str]]:
    return {
        str(path.relative_to(ROOT)).replace("\\", "/"): _imports(path)
        for path in ROOT.rglob("*.py")
        if "__pycache__" not in str(path)
    }


@pytest.mark.parametrize("relative,purpose", sorted(LOAD_BEARING.items()))
def test_a_load_bearing_module_has_a_live_caller(relative, purpose, import_graph):
    """A module the product never imports is not a feature. It is a file."""
    target = _module_path(relative)

    callers = [
        source for source, imported in import_graph.items()
        if source != relative and target in imported
    ]

    assert callers, (
        f"{relative} is imported by nothing in alphadesk/.\n"
        f"  What stops working: {purpose}\n"
        "  Unit tests will still pass - they import it themselves. That is "
        "exactly how this went unnoticed before."
    )


def test_the_registry_covers_every_module_it_names():
    """Guards the guard: a renamed file must not silently drop out of the check."""
    for relative in LOAD_BEARING:
        assert (ROOT / relative).exists(), f"{relative} no longer exists - update the registry"


def test_the_websocket_endpoint_is_the_authenticated_one():
    """The specific regression: `/ws/stream` once served an in-file hub that
    accepted anonymous connections and streamed portfolio data."""
    source = (ROOT / "api" / "app.py").read_text(encoding="utf-8")

    assert "from alphadesk.api.ws_endpoint import Hub" in source
    assert "hub.serve(ws)" in source
    assert "class Hub" not in source, "an in-file hub has been reintroduced"


def test_live_ticks_pass_through_the_gate():
    """A zero price during a vendor outage must not reach an indicator."""
    source = (ROOT / "api" / "app.py").read_text(encoding="utf-8")
    assert "tick_gate.filter(batch)" in source


def test_the_contract_middleware_is_registered():
    """A rate limit that is defined and never installed reads as a control in
    review and does nothing in production."""
    source = (ROOT / "api" / "app.py").read_text(encoding="utf-8")
    for middleware in ("RateLimitMiddleware", "IdempotencyMiddleware", "VersionMiddleware"):
        assert f"app.add_middleware({middleware}" in source


def test_the_redis_bus_has_a_subscriber():
    """GAPS §5.5: `bus.publish("ad:quotes", ...)` ran on every tick with zero
    subscribers anywhere in the codebase - `data/cache.py` had a caller (so the
    module-level dead-code check above passed), but half its contract, the
    subscribe side, was never called by anything. A relay loop has to exist
    and it has to run before the quote loop can publish anything."""
    source = (ROOT / "api" / "app.py").read_text(encoding="utf-8")
    assert "bus.subscribe(" in source
    assert '"ws_relay_task"' in source


def test_the_publication_gate_runs_inside_the_cycle():
    source = (ROOT / "services" / "cycle.py").read_text(encoding="utf-8")
    assert "publication.assess_readiness(" in source
    assert "publication.decide_publication(" in source
    assert "KILL_SWITCH.engaged" in source


def test_the_kill_switch_is_reachable_over_http():
    """A halt control nobody can press is not a control."""
    source = (ROOT / "api" / "app.py").read_text(encoding="utf-8")
    assert '@app.post("/api/system/kill-switch")' in source
    assert '@app.delete("/api/system/kill-switch")' in source


def test_corporate_actions_are_applied_before_indicators():
    """Order matters: adjusting after computing indicators fixes nothing."""
    source = (ROOT / "services" / "cycle.py").read_text(encoding="utf-8")

    adjust = source.index("ca_mod.adjusted_history(")
    compute = source.index("ind_mod.compute_all(")
    assert adjust < compute, "the series is adjusted after the indicators are built"


# ===========================================================================
# Route exposure
# ===========================================================================

# Endpoints that are deliberately reachable without a token. Everything else
# must carry an auth dependency. The list is explicit so opening a new one is a
# decision someone makes here, not a side effect of forgetting a parameter.
PUBLIC_ROUTES = {
    # the auth flow itself cannot require auth
    "/api/auth/login", "/api/auth/logout", "/api/auth/refresh", "/api/auth/register",
    "/api/auth/verify", "/api/auth/password/reset", "/api/auth/password/reset-request",
    # market reference data and the published track record
    "/api/universe", "/api/picks/top10", "/api/accuracy",
    # Finding out whether a listed company is covered is not privileged
    # information, and gating a lookup behind a login would be a strange door.
    "/api/search", "/api/search/suggest", "/api/stocks/{symbol}/related",
    # Parses a query and reports what it would select. Runs nothing, touches no
    # user data, and is fired on every keystroke — the run itself is guarded.
    "/api/analysis/themed/preview",
    "/api/stocks/{symbol}/candles", "/api/stocks/{symbol}/detail",
    "/api/stocks/{symbol}/intraday", "/api/stocks/{symbol}/price",
    "/api/stocks/{symbol}/research",
    # liveness, and the MCP surface description (schemas, no data)
    "/api/system/status", "/api/mcp/servers", "/api/mcp/permissions/{agent}",
}


def _all_routes(router):
    """Every concrete route, including those added with `include_router`.

    Current FastAPI keeps an included router as one `_IncludedRouter` object
    instead of copying its routes into `app.routes`, so a plain loop over
    `app.routes` silently skips every router (auth, notifications, decisions,
    filtered picks). Their paths already carry the router prefix.
    """
    for route in router.routes:
        original = getattr(route, "original_router", None)
        if original is not None:
            yield from _all_routes(original)
        else:
            yield route


def _unauthenticated_routes() -> set[str]:
    import inspect

    import alphadesk.api.app as app_module

    open_paths = set()
    for route in _all_routes(app_module.app):
        endpoint = getattr(route, "endpoint", None)
        path = getattr(route, "path", "")
        if endpoint is None or not path.startswith("/api"):
            continue
        parameters = inspect.signature(endpoint).parameters.values()
        guarded = any(
            "CurrentUser" in str(p.annotation)
            or "AdminUser" in str(p.annotation)
            or "Depends" in str(p.annotation)
            for p in parameters
        )
        if not guarded:
            open_paths.add(path)
    return open_paths


def test_no_endpoint_is_public_by_accident():
    """A route without an auth dependency is open to the internet.

    Two were: `/api/system/metrics`, which describes which stages are slow and
    how many users are connected, and `/api/backtest`, which replays 150
    sessions of the whole funnel for the cost of one unauthenticated request.
    """
    unexpected = _unauthenticated_routes() - PUBLIC_ROUTES
    assert not unexpected, (
        "these endpoints have no auth dependency and are not on the public "
        f"list: {sorted(unexpected)}"
    )


def test_the_public_list_has_not_gone_stale():
    """A path that no longer exists should leave the allowlist, or it silently
    permits a future route that happens to reuse the name."""
    import alphadesk.api.app as app_module

    live = {getattr(r, "path", "") for r in _all_routes(app_module.app)}
    assert not (PUBLIC_ROUTES - live), (
        f"routes on the public list that no longer exist: {sorted(PUBLIC_ROUTES - live)}"
    )
