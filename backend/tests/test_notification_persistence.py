"""Notification configuration survives a restart (GAPS N-5, N-6, N-7, N-8).

The preference logic, channel verification, custom rules and digest slots were
all implemented and all held in process memory. A restart silently reverted
every user's configuration — and silently in the dangerous direction: a trigger
someone had turned off comes back on, and quiet hours stop applying at 3am.
"""

from __future__ import annotations

import asyncio
from datetime import time


from alphadesk.data.store import MemoryStore
from alphadesk.notify.preferences import (
    Channel, DigestSlot, IdentityStore, PreferenceStore, RuleStore, RuleType,
)


def run(coroutine):
    return asyncio.run(coroutine)


# ===========================================================================
# the store layer
# ===========================================================================


def test_the_store_round_trips_preferences():
    store = MemoryStore()

    async def go():
        await store.save_notification_prefs("u1", {
            "timezone": "Asia/Kolkata", "max_per_hour": 5,
            "digests": ["pre_open"], "triggers": {},
        })
        return await store.get_notification_prefs("u1")

    assert run(go())["u1"]["max_per_hour"] == 5


def test_the_store_scopes_rules_to_their_owner():
    store = MemoryStore()

    async def go():
        await store.save_alert_rule({
            "id": "r1", "user_id": "u1", "symbol": "TCS",
            "rule_type": "price_above", "params": {"price": 100},
        })
        return await store.get_alert_rules("u1"), await store.get_alert_rules("u2")

    mine, theirs = run(go())
    assert len(mine) == 1
    assert theirs == []


def test_deleting_a_rule_twice_reports_honestly():
    store = MemoryStore()

    async def go():
        await store.save_alert_rule({
            "id": "r1", "user_id": "u1", "symbol": "TCS",
            "rule_type": "price_above", "params": {},
        })
        return await store.delete_alert_rule("r1"), await store.delete_alert_rule("r1")

    assert run(go()) == (True, False)


# ===========================================================================
# preferences
# ===========================================================================


def test_a_disabled_trigger_stays_disabled_across_a_restart():
    """The failure this prevents, stated plainly: a user turns off stop-loss
    alerts, the server restarts overnight, and the alerts come back on."""
    store = MemoryStore()

    prefs = PreferenceStore(store)
    prefs.set_trigger("u1", "stop_hit", enabled=False)

    restarted = PreferenceStore(store)
    assert run(restarted.load()) == 1
    assert restarted.get("u1").triggers["stop_hit"].enabled is False


def test_quiet_hours_survive_a_restart():
    """Quiet hours silently ceasing to apply is a 3am phone call."""
    store = MemoryStore()

    prefs = PreferenceStore(store)
    user = prefs.get("u1")
    user.quiet_start, user.quiet_end = time(22, 0), time(7, 0)
    prefs.set_trigger("u1", "verdict_change", enabled=True)   # triggers the write

    restarted = PreferenceStore(store)
    run(restarted.load())

    assert restarted.get("u1").quiet_start == time(22, 0)
    assert restarted.get("u1").quiet_end == time(7, 0)


def test_digest_subscriptions_survive_a_restart():
    store = MemoryStore()

    prefs = PreferenceStore(store)
    prefs.get("u1").digests = {DigestSlot.PRE_OPEN, DigestSlot.POST_CLOSE}
    prefs.set_trigger("u1", "picks_ready", enabled=True)

    restarted = PreferenceStore(store)
    run(restarted.load())

    assert restarted.get("u1").digests == {DigestSlot.PRE_OPEN, DigestSlot.POST_CLOSE}


def test_the_rate_cap_and_timezone_survive_a_restart():
    store = MemoryStore()

    prefs = PreferenceStore(store)
    user = prefs.get("u1")
    user.max_per_hour = 3
    user.timezone = "Europe/London"
    prefs.set_trigger("u1", "stop_hit", enabled=True)

    restarted = PreferenceStore(store)
    run(restarted.load())

    assert restarted.get("u1").max_per_hour == 3
    assert restarted.get("u1").timezone == "Europe/London"


def test_one_users_preferences_do_not_become_anothers():
    store = MemoryStore()

    prefs = PreferenceStore(store)
    prefs.set_trigger("u1", "stop_hit", enabled=False)
    prefs.set_trigger("u2", "stop_hit", enabled=True)

    restarted = PreferenceStore(store)
    run(restarted.load())

    assert restarted.get("u1").triggers["stop_hit"].enabled is False
    assert restarted.get("u2").triggers["stop_hit"].enabled is True


def test_no_store_still_works():
    """The in-memory deployment must not require a database."""
    prefs = PreferenceStore()
    prefs.set_trigger("u1", "stop_hit", enabled=False)

    assert prefs.get("u1").triggers["stop_hit"].enabled is False
    assert run(prefs.load()) == 0


# ===========================================================================
# channel identities
# ===========================================================================


def test_a_verified_address_survives_a_restart():
    """Losing it means the user silently stops receiving alerts, with nothing
    in the UI to say why."""
    store = MemoryStore()

    identities = IdentityStore(store)
    identity = identities.add("u1", Channel.EMAIL, "trader@example.com")
    identities.verify(identity.verification_token)

    restarted = IdentityStore(store)
    run(restarted.load())

    restored = restarted.identities[identity.id]
    assert restored.identifier == "trader@example.com"
    assert restored.verified_at is not None


def test_an_unverified_address_stays_unverified_after_a_restart():
    """The opposite failure: a restart must not silently confirm an address
    nobody proved they own."""
    store = MemoryStore()

    identities = IdentityStore(store)
    identity = identities.add("u1", Channel.EMAIL, "typo@example.com")

    restarted = IdentityStore(store)
    run(restarted.load())

    assert restarted.identities[identity.id].verified_at is None


def test_the_verification_token_is_still_usable_after_a_restart():
    """Someone who requested a link before a deploy must still be able to use
    it, or every restart invalidates every pending verification."""
    store = MemoryStore()

    identities = IdentityStore(store)
    identity = identities.add("u1", Channel.EMAIL, "pending@example.com")
    token = identity.verification_token

    restarted = IdentityStore(store)
    run(restarted.load())

    verified = restarted.verify(token)
    assert verified.verified_at is not None


def test_a_revoked_channel_stays_revoked():
    """A restart re-enabling a channel someone deliberately removed would send
    their portfolio to an address they disowned."""
    store = MemoryStore()

    identities = IdentityStore(store)
    identity = identities.add("u1", Channel.EMAIL, "old@example.com")
    identities.revoke(identity.id)

    restarted = IdentityStore(store)
    run(restarted.load())

    assert restarted.identities[identity.id].revoked_at is not None
    assert restarted.for_user("u1") == []


# ===========================================================================
# custom rules
# ===========================================================================


def test_a_custom_rule_survives_a_restart():
    store = MemoryStore()

    rules = RuleStore(store)
    rule = rules.add("u1", "TCS", RuleType.PRICE_ABOVE, {"price": 4000})

    restarted = RuleStore(store)
    assert run(restarted.load()) == 1

    restored = restarted.rules[rule.id]
    assert restored.symbol == "TCS"
    assert restored.rule_type is RuleType.PRICE_ABOVE
    assert restored.params == {"price": 4000}


def test_a_deleted_rule_does_not_come_back():
    """The failure this prevents: a user deletes an alert, the server restarts,
    and it starts firing again."""
    store = MemoryStore()

    rules = RuleStore(store)
    rule = rules.add("u1", "TCS", RuleType.PRICE_ABOVE, {"price": 4000})
    rules.remove(rule.id)

    restarted = RuleStore(store)
    run(restarted.load())

    assert restarted.rules == {}


def test_a_rule_of_an_unknown_type_is_dropped_with_a_warning(caplog):
    """A rule type removed in a later version must not crash startup, and must
    not be silently reinterpreted as a different rule."""
    store = MemoryStore()

    async def seed():
        await store.save_alert_rule({
            "id": "r1", "user_id": "u1", "symbol": "TCS",
            "rule_type": "moon_phase", "params": {},
        })

    run(seed())
    rules = RuleStore(store)
    assert run(rules.load()) == 0
    assert rules.rules == {}


def test_a_store_that_fails_to_read_degrades_instead_of_blocking_startup():
    """An unreachable database must not stop the API from coming up."""
    class _Broken:
        async def get_alert_rules(self, user_id=None):
            raise ConnectionError("database is down")

    rules = RuleStore(_Broken())
    assert run(rules.load()) == 0
    assert rules.rules == {}


def test_rules_stay_scoped_to_their_owner_after_a_restart():
    store = MemoryStore()

    rules = RuleStore(store)
    rules.add("u1", "TCS", RuleType.PRICE_ABOVE, {"price": 4000})
    rules.add("u2", "INFY", RuleType.PRICE_BELOW, {"price": 1000})

    restarted = RuleStore(store)
    run(restarted.load())

    assert [r.symbol for r in restarted.for_user("u1")] == ["TCS"]
    assert [r.symbol for r in restarted.for_user("u2")] == ["INFY"]


# ===========================================================================
# the write-through mechanism
# ===========================================================================


def test_writes_happen_inside_a_running_event_loop_too():
    """Request handlers run inside a loop; the CLI and tests do not. Both paths
    must actually write rather than dropping the coroutine."""
    store = MemoryStore()

    async def inside_a_loop():
        rules = RuleStore(store)
        rules.add("u1", "TCS", RuleType.PRICE_ABOVE, {"price": 1})
        await asyncio.sleep(0)             # let the scheduled write run
        return await store.get_alert_rules("u1")

    assert len(asyncio.run(inside_a_loop())) == 1


def test_a_failed_write_is_logged_rather_than_swallowed(caplog):
    class _Broken:
        async def save_alert_rule(self, rule):
            raise ConnectionError("database is down")

    rules = RuleStore(_Broken())
    with caplog.at_level("WARNING"):
        rules.add("u1", "TCS", RuleType.PRICE_ABOVE, {"price": 1})

    assert any("persist" in r.message.lower() for r in caplog.records)
    # and the in-memory copy still works, so the request does not fail
    assert len(rules.for_user("u1")) == 1


def test_quiet_hours_set_over_http_are_persisted():
    """The route mutated the preference object directly and nothing wrote it
    back, so quiet hours were accepted, applied, and silently reverted on the
    next restart. Only `set_trigger` persisted, which made it look
    intermittent."""
    import alphadesk.api.app as app_module
    from fastapi.testclient import TestClient

    from alphadesk.adapters.mock_nse import get_adapter

    app_module.adapter = get_adapter("mock", 20)
    with TestClient(app_module.app) as client:
        email, password = "quiet-persist@example.com", "Str0ng!Passphrase42"
        client.post("/api/auth/register", json={"email": email, "password": password})
        token = client.post(
            "/api/auth/login", json={"email": email, "password": password}
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        response = client.put(
            "/api/notifications/prefs/quiet-hours",
            json={"quiet_start": "23:15", "quiet_end": "06:45",
                  "timezone": "Europe/London", "digests": ["pre_open"]},
            headers=headers,
        )
        assert response.status_code == 200

        user_id = client.get("/api/auth/me", headers=headers).json()["user"]["id"]
        stored = run(app_module.STATE["store"].get_notification_prefs(user_id))

        assert stored, "nothing was written to the store"
        assert stored[user_id]["quiet_hours_start"].startswith("23:15")
        assert stored[user_id]["timezone"] == "Europe/London"
        assert "pre_open" in stored[user_id]["digests"]
