"""A data outage is reported as one, not as a market view (GAPS R-5).

`INSUFFICIENT_DATA` existed as a per-symbol publication state, but the cycle upstream
of it dropped any symbol with too little history *silently*, then classified the
market from whatever survived. With the feed down that meant an empty universe
measured as breadth 0% - a bearish regime nobody observed - and the run ended
"no symbol passed the screen", which reads as a market opinion. The regime then
went out as a regime-flip notification.
"""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest

from alphadesk.adapters.mock_nse import get_adapter
from alphadesk.services import cycle


@pytest.fixture(autouse=True)
def _clean_desk():
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)
    yield
    cycle.KILL_SWITCH.engaged = False
    cycle.set_tradability(None)


@pytest.fixture(scope="module")
def adapter():
    return get_adapter("mock", 60)


class _Outage:
    """Proxy: `history` fails or returns nothing for the symbols in `dead`."""

    def __init__(self, inner, dead, mode="raise"):
        self._inner, self._dead, self._mode = inner, set(dead), mode

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def history(self, symbol, bars, as_of=None):
        if symbol in self._dead:
            if self._mode == "raise":
                raise ConnectionError("vendor down")
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        return (self._inner.history(symbol, bars) if as_of is None
                else self._inner.history(symbol, bars, as_of=as_of))


def _symbols(adapter):
    return [u["symbol"] for u in adapter.universe()]


def _run(adapter):
    return asyncio.run(cycle.run_cycle(adapter))


@pytest.mark.parametrize("mode", ["raise", "empty"])
def test_a_total_outage_is_reported_as_missing_data_with_no_regime(adapter, mode):
    """The headline failure: no data, but a confident bearish regime."""
    result = _run(_Outage(adapter, _symbols(adapter), mode))

    assert result.picks == []
    assert result.degraded
    assert "data unavailable" in result.degraded_reason
    assert "passed the screen" not in result.degraded_reason
    assert result.regime is None, "a regime nobody measured must not be reported"
    assert result.agent_stats["data_unavailable"]["count"] == len(_symbols(adapter))


def test_a_partial_outage_drops_the_dead_names_and_says_which(adapter):
    dead = set(_symbols(adapter)[:5])
    result = _run(_Outage(adapter, dead))

    assert result.regime is not None
    listed = {row["symbol"] for row in result.agent_stats["data_unavailable"]["symbols"]}
    assert listed == dead
    assert not ({p.symbol for p in result.picks} & dead)
    assert all(row["reason"] for row in result.agent_stats["data_unavailable"]["symbols"])


def test_below_the_coverage_floor_the_cycle_refuses_rather_than_classify_a_sliver(adapter):
    """Breadth and regime computed over a fifth of the universe describe that
    fifth, not the market."""
    names = _symbols(adapter)
    result = _run(_Outage(adapter, names[: int(len(names) * 0.8)]))

    assert result.regime is None and result.degraded
    assert "data unavailable" in result.degraded_reason


def test_a_healthy_feed_reports_zero_unavailable(adapter):
    """The null: nothing wrong must not read as something wrong."""
    result = _run(adapter)

    assert result.agent_stats["data_unavailable"]["count"] == 0
    assert result.regime is not None
    assert "data unavailable" not in (result.degraded_reason or "")


def test_a_missing_benchmark_index_is_reported_not_raised(adapter):
    """Without the index there is no relative strength and no regime. The cycle
    used to raise straight out of `run_cycle` (a 500 from the API)."""

    class _NoIndex(_Outage):
        def index_history(self, bars):
            raise ConnectionError("index feed down")

    result = _run(_NoIndex(adapter, []))

    assert result.degraded and result.regime is None
    assert "data unavailable" in result.degraded_reason and "benchmark" in result.degraded_reason


def test_an_outage_does_not_announce_a_regime_flip():
    """The consequence that made this matter: the unmeasured 'regime' went out as
    a desk-wide 'Market regime: ...' notification after every failed run."""
    from fastapi.testclient import TestClient

    import alphadesk.api.app as app_module
    from alphadesk.security.auth import Role

    healthy = get_adapter("mock", 30)
    app_module.adapter = healthy
    with TestClient(app_module.app) as client:
        email, password = "outage-admin@example.com", "Str0ng!Passphrase42"
        client.post("/api/auth/register", json={"email": email, "password": password})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        token = client.post("/api/auth/login", json={"email": email, "password": password}
                            ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        def flips():
            items = client.get("/api/notifications", headers=headers).json()["items"]
            return [n for n in items if n["trigger_type"] == "regime_flip"]

        # positive control: a measured regime does announce itself
        assert client.post("/api/analysis/run", json={}, headers=headers).status_code == 200
        before = flips()
        assert before, "the control run should have announced its regime"

        app_module.adapter = _Outage(healthy, [u["symbol"] for u in healthy.universe()])
        try:
            res = client.post("/api/analysis/run", json={}, headers=headers)
        finally:
            app_module.adapter = healthy

        assert res.status_code == 200
        assert res.json()["regime"] is None and res.json()["degraded"]
        assert flips() == before, "an unmeasured regime must not announce anything"
