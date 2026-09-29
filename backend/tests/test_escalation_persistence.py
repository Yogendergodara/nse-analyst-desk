"""An undelivered CRITICAL alert survives a restart (GAPS N-12).

`EscalationLog.records` was a Python list. The outstanding-escalations list is an
accountability record - "alerts nobody received" - and a restart silently emptied it,
the same bug 003/005 fixed for preferences and push subscriptions.
"""

from __future__ import annotations

import asyncio

from alphadesk.data.store import MemoryStore
from alphadesk.notify.preferences import EscalationLog


def _restart(store) -> EscalationLog:
    log_ = EscalationLog(store)
    asyncio.run(log_.load())
    return log_


def test_an_outstanding_escalation_survives_a_restart():
    store = MemoryStore()
    EscalationLog(store).record("n1", "system", "CRITICAL", ["email", "telegram"])

    after = _restart(store)

    assert [r.notification_id for r in after.outstanding] == ["n1"]
    assert after.outstanding[0].attempted == ["email", "telegram"]


def test_an_acknowledged_escalation_does_not_come_back_as_outstanding():
    """The dangerous direction is the reverse of most persistence bugs: a handled
    escalation reappearing trains operators to ignore the list."""
    store = MemoryStore()
    log_ = EscalationLog(store)
    log_.record("n1", "system", "CRITICAL", [])
    assert log_.acknowledge("n1")

    assert _restart(store).outstanding == []


def test_only_critical_alerts_are_recorded():
    store = MemoryStore()
    assert EscalationLog(store).record("n1", "system", "HIGH", []) is None
    assert _restart(store).records == []


def test_an_unreachable_store_degrades_instead_of_failing_the_alert_path():
    class _Broken(MemoryStore):
        async def save_escalation(self, row):
            raise ConnectionError("db down")

        async def get_escalations(self):
            raise ConnectionError("db down")

    log_ = EscalationLog(_Broken())
    assert log_.record("n1", "system", "CRITICAL", []) is not None     # still recorded in memory
    assert asyncio.run(log_.load()) == 0


def test_the_running_app_backs_its_escalation_log_with_the_store():
    from fastapi.testclient import TestClient

    import alphadesk.api.app as app_module
    from alphadesk.adapters.mock_nse import get_adapter

    app_module.adapter = get_adapter("mock", 30)
    with TestClient(app_module.app):
        assert app_module.STATE["escalations"].store is app_module.STATE["store"]
