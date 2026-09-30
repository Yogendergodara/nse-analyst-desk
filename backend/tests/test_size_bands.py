"""Size bands from AMFI's rank-100 and rank-250 market-cap cut-offs (H9 / G6 / P-4).

The category rule is public regulation (SEBI circular SEBI/HO/IMD/DF3/CIR/P/2017/114): large =
rank 1-100, mid = 101-250, small = 251+. AMFI publishes the ranked list half-yearly; the owner
decided on personal, non-commercial use, so only the two cut-off values and the list date are
stored (never the list), and every answer that uses them shows the list date. Live market cap
is classified against them.

An approximation, stated: AMFI ranks by SIX-MONTH AVERAGE market cap across the whole listed
market; this compares CURRENT market cap with those two numbers.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
from datetime import date

import pytest

from alphadesk.data.size_bands import (
    EXPIRE_AFTER_DAYS, REFERENCE, WARN_AFTER_DAYS, SizeCutoffs, load_cutoffs,
)
from alphadesk.services.size_bands import AmfiSizeBands, market_cap_in_crore

CUT = SizeCutoffs(
    list_date=date(2026, 6, 30), large_min_cr=106346.15, mid_min_cr=33664.21,
    large_rank=100, mid_rank=250, source="AMFI", basis="test",
)


def _bands(caps, today=date(2026, 9, 29)):
    return AmfiSizeBands(CUT, caps, today=today)


# ------------------------------------------------------- the stored reference


def test_the_reference_file_holds_the_published_rule_constants():
    """Transcription errors look plausible: 100 and 250 are SEBI's, and must not drift."""
    raw = json.loads(pathlib.Path(REFERENCE).read_text(encoding="utf-8"))
    assert raw["large_rank"] == 100 and raw["mid_rank"] == 250
    assert "SEBI/HO/IMD/DF3/CIR/P/2017/114" in raw["rule"]
    assert raw["list_date"] == "2026-06-30" and "amfiindia.com" in raw["source_url"]


def test_the_reference_file_stores_two_cutoffs_not_the_list():
    """The terms of use forbid storing a significant portion of the list."""
    raw = json.loads(pathlib.Path(REFERENCE).read_text(encoding="utf-8"))
    numbers = [v for v in raw.values() if isinstance(v, (int, float)) and v > 1000]
    assert len(numbers) == 2
    assert pathlib.Path(REFERENCE).stat().st_size < 4000, "this is a cut-off file, not a list"


def test_the_loaded_cutoffs_are_ordered_and_dated():
    cutoffs = load_cutoffs()
    assert cutoffs is not None and cutoffs.large_min_cr > cutoffs.mid_min_cr > 0
    assert cutoffs.list_date == date(2026, 6, 30)


def test_a_missing_or_corrupt_reference_means_unavailable_not_a_guess(tmp_path):
    assert load_cutoffs(tmp_path / "nope.json") is None
    (tmp_path / "bad.json").write_text("{not json")
    assert load_cutoffs(tmp_path / "bad.json") is None
    (tmp_path / "inverted.json").write_text(json.dumps({
        "list_date": "2026-06-30", "large_min_cr": 100.0, "mid_min_cr": 500.0,
        "large_rank": 100, "mid_rank": 250, "source": "x", "basis": "x"}))
    assert load_cutoffs(tmp_path / "inverted.json") is None


# --------------------------------------------------------------- classifying


def test_the_boundaries_are_exact():
    b = _bands({"L": 106346.15, "L-": 106346.14, "M": 33664.21, "M-": 33664.20, "S": 500.0})
    assert [b.band_of(s) for s in ("L", "L-", "M", "M-", "S")] == \
        ["large", "mid", "mid", "small", "small"]


def test_an_unknown_market_cap_is_unclassified_never_small():
    """None is not zero: a missing figure would otherwise read as the smallest company."""
    b = _bands({"X": None})
    assert b.band_of("X") is None and b.band_of("NOT_THERE") is None


def test_a_mid_tier_selection_contains_no_large_and_no_small():
    caps = {"A": 200000.0, "B": 90000.0, "C": 50000.0, "D": 34000.0, "E": 30000.0, "F": 900.0}
    b = _bands(caps)
    assert [s for s in caps if b.band_of(s) == "mid"] == ["B", "C", "D"]


# ---------------------------------------------------------------- units


def test_market_cap_is_normalised_to_rupees_crore():
    class Rupees:                      # yfinance: marketCap in rupees
        MARKET_CAP_INR_PER_UNIT = 1.0

    class Crore:                       # the mock: already crore
        MARKET_CAP_INR_PER_UNIT = 1e7

    assert market_cap_in_crore(Rupees(), 1.2e12) == pytest.approx(120000.0)
    assert market_cap_in_crore(Crore(), 120000.0) == pytest.approx(120000.0)
    assert market_cap_in_crore(Rupees(), None) is None


def test_an_adapter_that_does_not_declare_its_unit_is_not_classified():
    """Guessing a unit is how a 10^7 error gets into every size band."""
    class Silent:
        pass

    assert market_cap_in_crore(Silent(), 1.2e12) is None


def test_both_real_adapters_declare_their_unit():
    from alphadesk.adapters.mock_nse import MockNSEAdapter
    from alphadesk.adapters.yfinance_nse import YFinanceNSEAdapter as YFinanceAdapter

    assert MockNSEAdapter.MARKET_CAP_INR_PER_UNIT == 1e7
    assert YFinanceAdapter.MARKET_CAP_INR_PER_UNIT == 1.0


def test_query_metrics_reports_market_cap_in_crore_whatever_the_feed_uses(monkeypatch):
    import alphadesk.api.app as app_module

    class Feed:
        MARKET_CAP_INR_PER_UNIT = 1.0
        name = "feed"

        def fundamentals(self, symbol):
            return {"pe": 20.0}

        def financials(self, symbol):
            return {"current": {"market_cap": 1.2e12}}

        def history(self, symbol, days, as_of=None):
            import pandas as pd
            return pd.DataFrame()

    monkeypatch.setattr(app_module, "adapter", Feed())
    app_module.STATE["query_metrics"] = None
    metrics = asyncio.run(app_module._query_metrics([{"symbol": "X", "name": "X", "sector": "IT"}]))
    assert metrics["X"]["market_cap"] == pytest.approx(120000.0)
    app_module.STATE["query_metrics"] = None


# ------------------------------------------------------------- freshness


def test_the_bands_say_which_list_they_come_from():
    info = _bands({}).describe()
    assert info["list_date"] == "2026-06-30" and info["source"] == "AMFI"
    assert "AMFI list dated 2026-06-30" in info["label"]
    assert info["large_min_cr"] == 106346.15 and info["mid_min_cr"] == 33664.21


def test_a_fresh_list_carries_no_warning():
    assert _bands({}, today=date(2026, 9, 29)).describe()["warning"] is None


def test_a_stale_list_is_used_but_warns():
    late = date.fromordinal(CUT.list_date.toordinal() + WARN_AFTER_DAYS + 1)
    b = _bands({"X": 50000.0}, today=late)
    assert b.available and b.band_of("X") == "mid" and "days old" in b.describe()["warning"]


def test_an_expired_list_is_refused_loudly_not_used_silently():
    """The calendar rule again: a control that quietly runs on outdated data is worse than none."""
    dead = date.fromordinal(CUT.list_date.toordinal() + EXPIRE_AFTER_DAYS + 1)
    b = _bands({"X": 50000.0}, today=dead)
    assert not b.available and "2026-06-30" in b.unavailable_reason
    assert "AMFI" in b.unavailable_reason


# --------------------------------------------- through the running route


def test_a_mid_tier_query_returns_only_mid_caps_and_shows_the_list_date(monkeypatch):
    from fastapi.testclient import TestClient

    import alphadesk.api.app as app_module
    import alphadesk.api.filtered_routes as routes
    from alphadesk.adapters.mock_nse import get_adapter
    from alphadesk.agents.research_verdict import Verdict
    from alphadesk.security.auth import Role
    from alphadesk.services.filtered_top import VerdictCache

    class Approve:
        async def judge(self, candidate, reading_text, questions=()):
            return Verdict(symbol=candidate.symbol, verdict="approve", summary="ok")

    monkeypatch.setattr(routes, "QUERY_LLM_FACTORY", None)
    monkeypatch.setattr(routes, "RESEARCH_AGENT_FACTORY", lambda: Approve())
    monkeypatch.setattr(routes, "VERDICT_CACHE", VerdictCache(ttl_seconds=60))
    app_module.adapter = get_adapter("mock", 502)
    app_module.STATE["query_metrics"] = None

    with TestClient(app_module.app, raise_server_exceptions=False) as client:
        email, password = "bands@example.com", "Str0ng!Passphrase42"
        client.post("/api/auth/register", json={"email": email, "password": password})
        service = app_module.STATE["auth"]
        service.users[service._by_email[email]].role = Role.ADMIN
        token = client.post("/api/auth/login", json={"email": email, "password": password}
                            ).json()["access_token"]
        bus = app_module.STATE.get("bus")
        if bus is not None:
            bus.clear_rate_limits()
        out = client.post("/api/picks/filtered", json={"query": "top 10 mid tier chemical companies"},
                          headers={"Authorization": f"Bearer {token}"}).json()
        metrics = asyncio.run(app_module._query_metrics(app_module.adapter.universe()))

    assert out["status"] == "ok" and out["rows"], out.get("message")
    bands = AmfiSizeBands(load_cutoffs(), {s: m.get("market_cap") for s, m in metrics.items()})
    assert all(bands.band_of(r["symbol"]) == "mid" for r in out["rows"])
    assert out["size_bands"]["list_date"] == "2026-06-30"
    assert "AMFI list dated 2026-06-30" in out["size_bands"]["label"]


# ----------------------------------------------------------- compliance


def test_the_compliance_register_records_the_condition_of_use():
    text = (pathlib.Path(REFERENCE).resolve().parents[4] / "docs" / "COMPLIANCE.md").read_text(
        encoding="utf-8")
    assert "AMFI" in text and "non-commercial" in text and "licensed" in text
    assert "Yahoo" in text
