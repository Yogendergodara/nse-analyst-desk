"""API contract and WebSocket protocol tests (GAPS §11)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest

from alphadesk.api.contracts import (
    API_VERSION, DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE, Cursor, FilterError,
    IdempotencyConflict, IdempotencyStore, PageParams, VersionError, apply_filters,
    limit_for, negotiate_version, paginate, parse_filters, parse_sort,
    rate_limit_headers, retry_after_seconds, timeout_for, version_headers,
)
from alphadesk.api.ws_protocol import (
    AUTH_TIMEOUT_SECONDS, HEARTBEAT_TIMEOUT, MAX_SUBSCRIPTIONS, BackpressurePolicy,
    CloseCode, Connection, ConnectionRegistry, ProtocolError, ReplayBuffer,
    ServerMessage, error_frame, handle_resume, handle_subscribe, handle_unsubscribe,
    validate_message, welcome_frame,
)


def _rows(n: int) -> list[dict]:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [
        {"id": f"r{i:03d}", "created_at": (base + timedelta(minutes=i)).isoformat(),
         "severity": "HIGH" if i % 2 else "LOW", "symbol": "TCS" if i % 3 else "INFY"}
        for i in range(n)
    ]


# ============================================================ pagination


def test_a_first_page_returns_the_limit_and_a_cursor():
    page = paginate(_rows(100), PageParams(limit=10))
    assert len(page.items) == 10
    assert page.has_more and page.next_cursor


def test_paging_through_visits_every_row_exactly_once():
    rows = _rows(55)
    seen, cursor = [], None

    for _ in range(10):
        page = paginate(rows, PageParams(limit=10, cursor=cursor))
        seen.extend(item["id"] for item in page.items)
        if not page.has_more:
            break
        cursor = page.next_cursor

    assert len(seen) == 55
    assert len(set(seen)) == 55, "no row may appear on two pages"


def test_a_row_inserted_while_paging_cannot_shift_a_later_page():
    """The reason for cursors over LIMIT/OFFSET: with offsets an insert shifts
    every subsequent page and the client silently skips a record."""
    rows = _rows(30)
    first = paginate(rows, PageParams(limit=10))

    rows.append({"id": "r999", "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc)
                 .isoformat(), "severity": "HIGH", "symbol": "TCS"})

    second = paginate(rows, PageParams(limit=10, cursor=first.next_cursor))
    overlap = {i["id"] for i in first.items} & {i["id"] for i in second.items}
    assert overlap == set(), "an insert must not cause a repeat or a skip"


def test_the_last_page_reports_no_more():
    page = paginate(_rows(5), PageParams(limit=10))
    assert len(page.items) == 5
    assert not page.has_more and page.next_cursor is None


def test_an_empty_result_is_safe():
    page = paginate([], PageParams())
    assert page.items == [] and not page.has_more


def test_the_page_size_is_capped():
    with pytest.raises(Exception):
        PageParams(limit=MAX_PAGE_SIZE + 1)
    assert PageParams().limit == DEFAULT_PAGE_SIZE


def test_a_cursor_round_trips():
    cursor = Cursor(ts="2026-01-01T00:00:00", id="r001")
    assert Cursor.decode(cursor.encode()) == cursor


def test_a_malformed_cursor_starts_from_the_beginning_rather_than_erroring():
    assert Cursor.decode("not-a-cursor") is None
    page = paginate(_rows(20), PageParams(limit=5, cursor="garbage"))
    assert len(page.items) == 5


def test_ascending_order_is_supported():
    page = paginate(_rows(20), PageParams(limit=5, order="asc"))
    assert page.items[0]["id"] == "r000"


# ============================================================ filtering


def test_allowed_filters_pass_through():
    assert parse_filters("notifications", {"severity": "HIGH"}) == {"severity": "HIGH"}


def test_an_unknown_filter_is_rejected_rather_than_forwarded():
    """Passing arbitrary query params into a store call is an injection surface."""
    with pytest.raises(FilterError, match="unknown filter"):
        parse_filters("notifications", {"'; DROP TABLE users; --": "x"})


def test_none_values_are_dropped():
    assert parse_filters("notifications", {"severity": None}) == {}


def test_filters_are_applied():
    filtered = apply_filters(_rows(20), {"severity": "HIGH"})
    assert filtered and all(r["severity"] == "HIGH" for r in filtered)


def test_sorting_is_allow_listed():
    assert parse_sort("picks", "conviction") == "conviction"
    assert parse_sort("picks", "-conviction") == "-conviction"
    with pytest.raises(FilterError, match="cannot sort"):
        parse_sort("picks", "secret_column")


def test_no_sort_is_valid():
    assert parse_sort("picks", None) is None


# ============================================================ idempotency


def test_a_retried_request_returns_the_cached_response():
    """Without this a client that times out and retries ends up holding two
    positions."""
    store = IdempotencyStore()
    request = store.hash_request("POST", "/api/portfolio/positions",
                                 {"symbol": "TCS", "qty": 10})

    assert store.lookup("key-1", request) is None
    store.store("key-1", request, 201, {"id": "p1"})

    cached = store.lookup("key-1", request)
    assert cached is not None and cached.response == {"id": "p1"}
    assert store.stats()["hits"] == 1


def test_reusing_a_key_for_a_different_body_is_a_conflict():
    store = IdempotencyStore()
    first = store.hash_request("POST", "/api/portfolio/positions", {"symbol": "TCS"})
    second = store.hash_request("POST", "/api/portfolio/positions", {"symbol": "INFY"})
    store.store("key-1", first, 201, {"id": "p1"})

    with pytest.raises(IdempotencyConflict, match="different request"):
        store.lookup("key-1", second)


def test_an_expired_record_is_not_served():
    store = IdempotencyStore()
    request = store.hash_request("POST", "/x", {})
    record = store.store("key-1", request, 201, {"ok": True})
    record.created_at = datetime.now(timezone.utc) - timedelta(hours=48)

    assert store.lookup("key-1", request) is None


def test_the_request_hash_is_order_independent():
    store = IdempotencyStore()
    a = store.hash_request("POST", "/x", {"a": 1, "b": 2})
    b = store.hash_request("POST", "/x", {"b": 2, "a": 1})
    assert a == b


def test_expired_records_are_purged():
    store = IdempotencyStore()
    request = store.hash_request("POST", "/x", {})
    record = store.store("k", request, 201, {})
    record.created_at = datetime.now(timezone.utc) - timedelta(days=2)
    assert store.purge_expired() == 1


# ============================================================ rate limits


def test_an_expensive_endpoint_is_limited_more_tightly_than_a_read():
    """One global limit is either too tight for reads or far too loose for a
    full LLM cycle."""
    cycle = limit_for("POST", "/api/analysis/run")
    read = limit_for("GET", "/api/picks/top10")
    assert cycle.requests < read.requests


def test_login_is_limited_by_ip_not_by_user():
    """Credential stuffing has no user to limit by."""
    limit = limit_for("POST", "/api/auth/login")
    assert limit.scope == "ip" and limit.requests <= 10


def test_a_wildcard_path_matches():
    limit = limit_for("POST", "/api/stocks/TCS/research")
    assert limit.requests == 20


def test_an_unknown_endpoint_falls_back_to_the_default():
    assert limit_for("PATCH", "/api/whatever").requests == 300


def test_rate_limit_headers_let_a_client_back_off():
    reset_at = time.time() + 60
    headers = rate_limit_headers(limit_for("GET", "/api/picks/top10"), 5, reset_at)
    assert headers["X-RateLimit-Remaining"] == "5"
    assert "per" in headers["X-RateLimit-Policy"]


def test_retry_after_is_never_zero():
    assert retry_after_seconds(time.time() - 10) >= 1


# ============================================================ versioning


def test_no_requested_version_gets_the_current_one():
    version, warning = negotiate_version(None)
    assert version == API_VERSION and warning is None


def test_a_supported_version_is_honoured():
    assert negotiate_version(API_VERSION)[0] == API_VERSION


def test_an_unknown_version_is_refused_with_the_supported_list():
    with pytest.raises(VersionError, match="supported"):
        negotiate_version("1999-01-01")


def test_version_headers_advertise_the_latest():
    headers = version_headers(API_VERSION)
    assert headers["X-API-Version"] == API_VERSION
    assert headers["X-API-Latest"] == API_VERSION


def test_a_deprecated_version_warns_with_a_sunset_date():
    from alphadesk.api import contracts

    contracts.DEPRECATED_VERSIONS["2025-01-01"] = "2027-01-01"
    try:
        version, warning = negotiate_version("2025-01-01")
        assert version == "2025-01-01"
        assert "2027-01-01" in warning
        assert version_headers(version, warning)["Deprecation"] == "true"
    finally:
        contracts.DEPRECATED_VERSIONS.clear()


# ============================================================ timeouts


def test_slow_endpoints_get_a_longer_budget():
    assert timeout_for("POST", "/api/stocks/TCS/research") > timeout_for("GET", "/api/picks")
    assert timeout_for("GET", "/anything") == 15.0


# ======================================================= WS: authentication


def test_the_welcome_frame_states_the_contract():
    frame = welcome_frame("c1", 42)
    assert frame["protocol_version"]
    assert frame["auth_timeout_seconds"] == AUTH_TIMEOUT_SECONDS
    assert "auth" in frame["note"]


def test_subscribing_before_authenticating_is_refused():
    """The REST API required a token; the socket streaming the same data did not."""
    connection = Connection(id="c1")
    with pytest.raises(ProtocolError) as exc:
        handle_subscribe(connection, {"symbols": ["TCS"]})
    assert exc.value.code == CloseCode.UNAUTHENTICATED


def test_authentication_marks_the_connection():
    registry = ConnectionRegistry()
    connection = registry.open("c1")
    ok, reason = registry.authenticate("c1", "u1")
    assert ok and reason is None and connection.authenticated


def test_connections_per_user_are_capped():
    """A reconnect loop otherwise exhausts file descriptors, and every socket is
    still being fanned out to."""
    registry = ConnectionRegistry(max_per_user=2)
    for i in range(2):
        registry.open(f"c{i}")
        assert registry.authenticate(f"c{i}", "u1")[0]

    registry.open("c9")
    ok, reason = registry.authenticate("c9", "u1")
    assert not ok and "limit" in reason
    assert registry.stats()["rejected"] == 1


def test_a_connection_that_never_authenticates_is_identified():
    registry = ConnectionRegistry()
    connection = registry.open("c1")
    connection.opened_at = time.monotonic() - (AUTH_TIMEOUT_SECONDS + 5)
    assert [c.id for c in registry.unauthenticated()] == ["c1"]


def test_chatter_does_not_extend_the_authentication_window():
    """The window runs from connect, not from last activity.

    Keyed off `last_seen`, an anonymous client could hold a socket open forever
    by sending a frame every few seconds — precisely the client you most want
    to shed.
    """
    registry = ConnectionRegistry()
    connection = registry.open("noisy")
    connection.opened_at = time.monotonic() - (AUTH_TIMEOUT_SECONDS + 5)
    connection.last_seen = time.monotonic()          # still chattering

    assert [c.id for c in registry.unauthenticated()] == ["noisy"]


def test_an_authenticated_connection_is_never_reaped_for_the_auth_window():
    registry = ConnectionRegistry()
    connection = registry.open("good")
    registry.authenticate("good", "u1")
    connection.opened_at = time.monotonic() - (AUTH_TIMEOUT_SECONDS * 100)

    assert registry.unauthenticated() == []


# ======================================================= WS: heartbeat


def test_a_half_open_connection_is_detected():
    """It looks perfectly healthy until you ask it."""
    connection = Connection(id="c1")
    connection.last_seen = time.monotonic() - (HEARTBEAT_TIMEOUT + 5)
    assert connection.stale()


def test_a_live_connection_is_not_stale():
    assert not Connection(id="c1").stale()


def test_a_ping_is_due_after_the_interval():
    connection = Connection(id="c1")
    assert not connection.needs_ping()
    connection.last_seen = time.monotonic() - 40
    assert connection.needs_ping()


def test_the_registry_lists_stale_connections():
    registry = ConnectionRegistry()
    registry.open("live")            # kept fresh; must not be reaped
    dead = registry.open("dead")
    dead.last_seen = time.monotonic() - 300
    assert [c.id for c in registry.stale()] == ["dead"]


# ======================================================= WS: subscriptions


def test_subscribing_records_symbols_and_channels():
    connection = Connection(id="c1", authenticated=True)
    frame = handle_subscribe(connection, {"symbols": ["tcs", "infy"],
                                          "channels": ["quotes", "alerts"]})
    assert frame["type"] == ServerMessage.SUBSCRIBED.value
    assert connection.subscriptions == {"TCS", "INFY"}


def test_the_subscription_limit_is_enforced():
    connection = Connection(id="c1", authenticated=True)
    with pytest.raises(ProtocolError) as exc:
        handle_subscribe(connection, {"symbols": [f"S{i}" for i in range(MAX_SUBSCRIPTIONS + 1)]})
    assert exc.value.code == CloseCode.SUBSCRIPTION_LIMIT


def test_unsubscribing_removes_only_the_named_symbols():
    connection = Connection(id="c1", authenticated=True, subscriptions={"TCS", "INFY"})
    handle_unsubscribe(connection, {"symbols": ["TCS"]})
    assert connection.subscriptions == {"INFY"}


def test_unsubscribing_with_no_symbols_clears_everything():
    connection = Connection(id="c1", authenticated=True, subscriptions={"TCS", "INFY"})
    handle_unsubscribe(connection, {})
    assert connection.subscriptions == set()


def test_a_malformed_subscribe_is_rejected():
    connection = Connection(id="c1", authenticated=True)
    with pytest.raises(ProtocolError, match="arrays"):
        handle_subscribe(connection, {"symbols": "TCS"})


# ======================================================= WS: sequencing


def test_messages_are_sequenced_monotonically():
    buffer = ReplayBuffer()
    first = buffer.append("quotes", {"symbol": "TCS"})
    second = buffer.append("quotes", {"symbol": "INFY"})
    assert second.sequence == first.sequence + 1


def test_a_reconnecting_client_receives_exactly_what_it_missed():
    """Without sequence numbers a gap is invisible."""
    buffer = ReplayBuffer()
    for i in range(10):
        buffer.append("quotes", {"i": i})

    missed, problem = buffer.since(6, {"quotes"})
    assert problem is None
    assert [m.sequence for m in missed] == [7, 8, 9, 10]


def test_a_current_client_receives_nothing():
    buffer = ReplayBuffer()
    buffer.append("quotes", {"i": 1})
    missed, problem = buffer.since(1, {"quotes"})
    assert missed == [] and problem is None


def test_replay_only_returns_subscribed_channels():
    buffer = ReplayBuffer()
    buffer.append("quotes", {"x": 1})
    buffer.append("alerts", {"x": 2})
    missed, _ = buffer.since(0, {"alerts"})
    assert [m.channel for m in missed] == ["alerts"]


def test_a_gap_too_old_to_fill_is_reported_honestly():
    """Handing back a partial replay the client mistakes for a complete one is
    worse than admitting the gap."""
    buffer = ReplayBuffer(size=5)
    for i in range(20):
        buffer.append("quotes", {"i": i})

    missed, problem = buffer.since(1, {"quotes"})
    assert missed == []
    assert problem and "resynchronise" in problem


def test_messages_older_than_the_window_are_not_replayed():
    buffer = ReplayBuffer(max_age=timedelta(seconds=0))
    buffer.append("quotes", {"i": 1})
    time.sleep(0.01)
    missed, problem = buffer.since(0, {"quotes"})
    assert missed == [] and problem


def test_resume_advances_the_client_sequence():
    buffer = ReplayBuffer()
    for i in range(5):
        buffer.append("quotes", {"i": i})

    connection = Connection(id="c1", authenticated=True, channels={"quotes"})
    frame, replayed = handle_resume(connection, {"seq": 2}, buffer)

    assert frame["type"] == ServerMessage.RESUMED.value
    assert frame["replayed"] == 3
    assert connection.last_sequence == 5
    assert len(replayed) == 3


def test_resume_reports_a_gap_it_cannot_fill():
    buffer = ReplayBuffer(size=3)
    for i in range(20):
        buffer.append("quotes", {"i": i})

    connection = Connection(id="c1", authenticated=True, channels={"quotes"})
    frame, replayed = handle_resume(connection, {"seq": 1}, buffer)

    assert frame["type"] == ServerMessage.GAP.value
    assert "snapshot" in frame["action"]
    assert replayed == []


def test_resume_requires_authentication():
    with pytest.raises(ProtocolError):
        handle_resume(Connection(id="c1"), {"seq": 1}, ReplayBuffer())


def test_a_non_integer_sequence_is_rejected():
    connection = Connection(id="c1", authenticated=True)
    with pytest.raises(ProtocolError, match="integer"):
        handle_resume(connection, {"seq": "abc"}, ReplayBuffer())


# ======================================================= WS: message validation


def test_an_oversized_message_is_refused():
    with pytest.raises(ProtocolError) as exc:
        validate_message("x" * 100_000)
    assert exc.value.code == CloseCode.MESSAGE_TOO_BIG


def test_malformed_json_is_refused():
    with pytest.raises(ProtocolError, match="malformed JSON"):
        validate_message("{not json")


def test_a_message_without_a_type_is_refused():
    with pytest.raises(ProtocolError, match="type"):
        validate_message('{"symbols": ["TCS"]}')


def test_a_valid_message_parses():
    assert validate_message('{"type": "subscribe"}')["type"] == "subscribe"


def test_an_error_frame_carries_a_code():
    frame = error_frame("bad", code="protocol_error", fatal=True)
    assert frame["type"] == ServerMessage.ERROR.value and frame["fatal"]


# ======================================================= WS: backpressure


def test_a_slow_client_is_sent_to_while_it_keeps_up():
    assert BackpressurePolicy().decide("quotes", 10)[0] == "send"


def test_quotes_are_dropped_rather_than_queued():
    """The next tick supersedes the last, so dropping loses nothing."""
    action, reason = BackpressurePolicy().decide("quotes", 500)
    assert action == "drop" and "supersedes" in reason


def test_alerts_are_never_dropped():
    """Dropping a stop-loss notification to protect a buffer defeats the point
    of the channel."""
    action, reason = BackpressurePolicy().decide("alerts", 500)
    assert action == "disconnect" and "cannot" in reason
