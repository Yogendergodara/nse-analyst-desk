"""Notification preference tests (GAPS N-5 … N-12)."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

import pytest

from alphadesk.domain.types import Notification
from alphadesk.notify.preferences import (
    Channel, DigestSlot, EscalationLog, IdentityStore, PreferenceStore, RuleStore, RuleType,
    TriggerPreference, UserPreferences, build_digest, due_digest,
)


def _note(severity: str = "HIGH", title: str = "t") -> Notification:
    return Notification(
        id="n1", symbol="TCS", trigger_type="verdict_change", severity=severity,
        title=title, body="b", created_at=datetime.now(timezone.utc),
    )


# ================================================ N-6 channel identities


def test_a_new_address_is_unusable_until_verified():
    store = IdentityStore()
    identity = store.add("u1", Channel.EMAIL, "a@example.com")

    assert not identity.usable
    assert identity.status == "pending_verification"

    store.verify(identity.verification_token)
    assert identity.usable and identity.status == "verified"


def test_an_unverified_address_never_receives_alerts():
    """A typo must not send someone else's portfolio to a stranger."""
    store = IdentityStore()
    store.add("u1", Channel.EMAIL, "typo@example.com")
    assert store.channels_for("u1") == set()


def test_a_verification_token_is_single_use():
    store = IdentityStore()
    identity = store.add("u1", Channel.EMAIL, "a@example.com")
    token = identity.verification_token
    store.verify(token)
    with pytest.raises(ValueError):
        store.verify(token)


def test_an_expired_verification_token_is_refused():
    store = IdentityStore()
    identity = store.add("u1", Channel.EMAIL, "a@example.com")
    identity.verification_expires = datetime.now(timezone.utc) - timedelta(hours=1)
    with pytest.raises(ValueError, match="expired"):
        store.verify(identity.verification_token)


def test_an_unknown_token_is_refused():
    with pytest.raises(ValueError, match="invalid"):
        IdentityStore().verify("nonsense")


def test_revoking_an_address_stops_delivery():
    store = IdentityStore()
    identity = store.add("u1", Channel.TELEGRAM, "12345")
    store.verify(identity.verification_token)
    assert identity.usable

    store.revoke(identity.id)
    assert not identity.usable and identity.status == "revoked"


def test_a_repeatedly_bouncing_address_is_retired():
    """N-9: retrying a dead mailbox forever is not resilience."""
    store = IdentityStore()
    identity = store.add("u1", Channel.EMAIL, "dead@example.com")
    store.verify(identity.verification_token)

    for _ in range(3):
        store.record_bounce(identity.id, "550 mailbox unavailable")

    assert not identity.usable
    assert identity.status == "retired_after_bounces"
    assert identity.last_bounce_reason.startswith("550")


def test_a_successful_delivery_clears_the_bounce_count():
    store = IdentityStore()
    identity = store.add("u1", Channel.EMAIL, "flaky@example.com")
    store.verify(identity.verification_token)

    store.record_bounce(identity.id, "451 temporary")
    store.record_success(identity.id)
    assert identity.bounces == 0 and identity.usable


def test_identities_are_scoped_to_their_owner():
    store = IdentityStore()
    a = store.add("u1", Channel.EMAIL, "a@example.com")
    b = store.add("u2", Channel.EMAIL, "b@example.com")
    store.verify(a.verification_token)
    store.verify(b.verification_token)

    assert [i.identifier for i in store.for_user("u1")] == ["a@example.com"]


# ==================================================== N-5 / N-10 preferences


def test_defaults_route_to_in_app_only():
    prefs = UserPreferences(user_id="u1")
    chosen, _ = prefs.routes(
        "verdict_change", "HIGH", {Channel.IN_APP, Channel.EMAIL},
        now=datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc),      # 11:30 IST
    )
    assert chosen == {Channel.IN_APP}


def test_a_disabled_trigger_suppresses_every_channel_with_a_reason():
    prefs = UserPreferences(user_id="u1")
    prefs.triggers["new_picks"] = TriggerPreference(enabled=False)

    chosen, suppressed = prefs.routes("new_picks", "HIGH", {Channel.IN_APP, Channel.EMAIL})
    assert chosen == set()
    assert all("disabled" in reason for reason in suppressed.values())


def test_the_severity_floor_is_enforced():
    prefs = UserPreferences(user_id="u1")
    prefs.triggers["new_picks"] = TriggerPreference(min_severity="HIGH")

    low, reasons = prefs.routes("new_picks", "MEDIUM", {Channel.IN_APP})
    assert low == set() and "floor" in next(iter(reasons.values()))

    high, _ = prefs.routes(
        "new_picks", "HIGH", {Channel.IN_APP},
        now=datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc),
    )
    assert high == {Channel.IN_APP}


def test_a_channel_without_a_verified_address_is_skipped_with_a_reason():
    prefs = UserPreferences(user_id="u1")
    prefs.triggers["stop_hit"] = TriggerPreference(
        channels={Channel.IN_APP, Channel.TELEGRAM}
    )
    chosen, suppressed = prefs.routes("stop_hit", "CRITICAL", {Channel.IN_APP})
    assert chosen == {Channel.IN_APP}
    assert "no verified address" in suppressed[Channel.TELEGRAM]


def test_quiet_hours_hold_normal_alerts_but_never_critical():
    prefs = UserPreferences(user_id="u1", quiet_start=time(22, 0), quiet_end=time(7, 0))
    midnight_ist = datetime(2026, 3, 2, 18, 30, tzinfo=timezone.utc)   # 00:00 IST

    quiet, reasons = prefs.routes("verdict_change", "HIGH", {Channel.IN_APP},
                                  now=midnight_ist)
    assert quiet == set() and "quiet hours" in reasons[Channel.IN_APP]

    critical, _ = prefs.routes("stop_hit", "CRITICAL", {Channel.IN_APP}, now=midnight_ist)
    assert critical == {Channel.IN_APP}


def test_quiet_hours_are_evaluated_in_the_users_own_timezone():
    """N-10. The same instant is quiet for one user and not for another."""
    ist = UserPreferences(user_id="a", timezone="Asia/Kolkata",
                          quiet_start=time(22, 0), quiet_end=time(7, 0))
    london = UserPreferences(user_id="b", timezone="Europe/London",
                             quiet_start=time(22, 0), quiet_end=time(7, 0))

    instant = datetime(2026, 3, 2, 18, 30, tzinfo=timezone.utc)   # 00:00 IST, 18:30 London
    assert ist.in_quiet_hours(instant)
    assert not london.in_quiet_hours(instant)


def test_an_unknown_timezone_falls_back_rather_than_crashing():
    prefs = UserPreferences(user_id="u1", timezone="Mars/Olympus")
    assert prefs.local_now() is not None


def test_a_window_that_crosses_midnight_is_handled():
    prefs = UserPreferences(user_id="u1", quiet_start=time(22, 0), quiet_end=time(7, 0))
    from alphadesk.domain.constants import IST

    assert prefs.in_quiet_hours(datetime(2026, 3, 2, 23, 0, tzinfo=IST))
    assert prefs.in_quiet_hours(datetime(2026, 3, 2, 3, 0, tzinfo=IST))
    assert not prefs.in_quiet_hours(datetime(2026, 3, 2, 12, 0, tzinfo=IST))


def test_preferences_persist_per_user():
    store = PreferenceStore()
    store.set_trigger("u1", "stop_hit", min_severity="LOW",
                      channels=["in_app", "telegram"])

    snapshot = store.snapshot("u1")
    assert snapshot["triggers"]["stop_hit"]["min_severity"] == "LOW"
    assert set(snapshot["triggers"]["stop_hit"]["channels"]) == {"in_app", "telegram"}
    assert store.snapshot("u2")["triggers"] == {}, "users must not share preferences"


# ============================================================ N-7 custom rules


@pytest.mark.parametrize(
    "rule_type,params,snapshot,expected",
    [
        (RuleType.PRICE_ABOVE, {"level": 100}, {"ltp": 105}, True),
        (RuleType.PRICE_ABOVE, {"level": 100}, {"ltp": 95}, False),
        (RuleType.PRICE_BELOW, {"level": 100}, {"ltp": 95}, True),
        (RuleType.PRICE_BELOW, {"level": 100}, {"ltp": 105}, False),
        (RuleType.PCT_MOVE, {"pct": 5}, {"change_pct": -6.2}, True),
        (RuleType.PCT_MOVE, {"pct": 5}, {"change_pct": 2.0}, False),
        (RuleType.VOLUME_SPIKE, {"ratio": 3}, {"volume_ratio_20d": 4.1}, True),
        (RuleType.VOLUME_SPIKE, {"ratio": 3}, {"volume_ratio_20d": 1.2}, False),
        (RuleType.INDICATOR_CROSS, {"indicator": "rsi14", "level": 70, "direction": "above"},
         {"rsi14": 74}, True),
        (RuleType.INDICATOR_CROSS, {"indicator": "rsi14", "level": 30, "direction": "below"},
         {"rsi14": 25}, True),
    ],
)
def test_custom_rules_evaluate_correctly(rule_type, params, snapshot, expected):
    store = RuleStore()
    rule = store.add("u1", "TCS", rule_type, params)
    triggered, _ = rule.evaluate(snapshot)
    assert triggered is expected


def test_a_rule_respects_its_cooldown():
    store = RuleStore()
    rule = store.add("u1", "TCS", RuleType.PRICE_ABOVE, {"level": 100})

    fired = store.evaluate({"TCS": {"ltp": 105}})
    assert len(fired) == 1

    again = store.evaluate({"TCS": {"ltp": 106}})
    assert again == [], "a rule must not fire on every tick"

    rule.last_fired_at = datetime.now(timezone.utc) - timedelta(hours=5)
    assert len(store.evaluate({"TCS": {"ltp": 107}})) == 1


def test_an_inactive_rule_never_fires():
    store = RuleStore()
    rule = store.add("u1", "TCS", RuleType.PRICE_ABOVE, {"level": 100})
    rule.active = False
    assert store.evaluate({"TCS": {"ltp": 200}}) == []


def test_rules_are_scoped_to_their_owner():
    store = RuleStore()
    store.add("u1", "TCS", RuleType.PRICE_ABOVE, {"level": 100})
    store.add("u2", "INFY", RuleType.PRICE_ABOVE, {"level": 100})
    assert [r.symbol for r in store.for_user("u1")] == ["TCS"]


def test_a_missing_indicator_does_not_fire_or_crash():
    store = RuleStore()
    rule = store.add("u1", "TCS", RuleType.INDICATOR_CROSS,
                     {"indicator": "adx14", "level": 25})
    assert rule.evaluate({"ltp": 100}) == (False, None)


def test_a_rule_can_be_removed():
    store = RuleStore()
    rule = store.add("u1", "TCS", RuleType.PRICE_ABOVE, {"level": 100})
    assert store.remove(rule.id)
    assert not store.remove(rule.id)


# ================================================================ N-8 digests


def test_a_digest_is_due_inside_its_window():
    prefs = UserPreferences(user_id="u1", digests={DigestSlot.PRE_OPEN})
    from alphadesk.domain.constants import IST

    assert due_digest(prefs, datetime(2026, 3, 2, 8, 47, tzinfo=IST)) is DigestSlot.PRE_OPEN
    assert due_digest(prefs, datetime(2026, 3, 2, 9, 30, tzinfo=IST)) is None
    assert due_digest(prefs, datetime(2026, 3, 2, 8, 30, tzinfo=IST)) is None


def test_only_subscribed_digests_are_due():
    from alphadesk.domain.constants import IST

    prefs = UserPreferences(user_id="u1", digests={DigestSlot.POST_CLOSE})
    assert due_digest(prefs, datetime(2026, 3, 2, 8, 47, tzinfo=IST)) is None
    assert due_digest(prefs, datetime(2026, 3, 2, 16, 17, tzinfo=IST)) is DigestSlot.POST_CLOSE


def test_digest_times_follow_the_users_timezone():
    from zoneinfo import ZoneInfo

    prefs = UserPreferences(user_id="u1", timezone="Europe/London",
                            digests={DigestSlot.PRE_OPEN})
    london_morning = datetime(2026, 3, 2, 8, 47, tzinfo=ZoneInfo("Europe/London"))
    assert due_digest(prefs, london_morning) is DigestSlot.PRE_OPEN


def test_a_digest_summarises_by_severity():
    notes = [_note("CRITICAL", "stop hit"), _note("HIGH", "verdict change"),
             _note("HIGH", "target hit"), _note("LOW", "regime")]
    digest = build_digest(DigestSlot.POST_CLOSE, notes)

    assert digest["title"] == "Post-close wrap"
    assert digest["count"] == 4
    assert "CRITICAL (1)" in digest["body"] and "HIGH (2)" in digest["body"]
    assert digest["severity"] == "LOW", "a digest must not itself be urgent"


def test_a_long_digest_is_truncated_with_a_count():
    notes = [_note("HIGH", f"alert {i}") for i in range(12)]
    body = build_digest(DigestSlot.MID_SESSION, notes)["body"]
    assert "and 7 more" in body


def test_an_empty_digest_says_so():
    assert "Nothing to report" in build_digest(DigestSlot.PRE_OPEN, [])["body"]


# ============================================================ N-12 escalation


def test_an_undeliverable_critical_alert_is_escalated():
    log_ = EscalationLog()
    record = log_.record("n1", "u1", "CRITICAL", ["email", "telegram"])

    assert record is not None
    assert len(log_.outstanding) == 1


def test_non_critical_failures_are_not_escalated():
    log_ = EscalationLog()
    assert log_.record("n2", "u1", "HIGH", ["email"]) is None
    assert log_.outstanding == []


def test_an_escalation_can_be_acknowledged():
    log_ = EscalationLog()
    log_.record("n1", "u1", "CRITICAL", ["email"])
    assert log_.acknowledge("n1")
    assert log_.outstanding == []
    assert not log_.acknowledge("n1"), "acknowledging twice is a no-op"


def test_escalation_records_which_channels_were_tried():
    log_ = EscalationLog()
    log_.record("n1", "u1", "CRITICAL", ["email", "telegram", "web_push"])
    assert log_.records[0].attempted == ["email", "telegram", "web_push"]
