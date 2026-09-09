"""Tracing, redaction and SLO tests (GAPS O-1 … O-5).

A trace is the easiest place in a system to leak a bearer token, so most of
these are redaction tests rather than timing tests.
"""

from __future__ import annotations

import time

import pytest

from alphadesk.tracing import (
    ALWAYS_SAMPLE_ABOVE_MS, REDACTED, SLOS, Tracer, bounded, configure_otel,
    current_trace_id, evaluate_slos, redact, start_trace,
)


@pytest.fixture
def tracer():
    return Tracer(sample_rate=1.0)      # keep everything, so assertions are stable


# ============================================================ O-1 spans


def test_a_span_records_its_duration(tracer):
    with tracer.span("cycle") as span:
        time.sleep(0.01)
    assert span.duration_ms >= 10
    assert tracer.spans[0].name == "cycle"


def test_nested_spans_form_a_parent_chain(tracer):
    with tracer.span("cycle"):
        with tracer.span("stage1"):
            with tracer.span("screen"):
                pass

    by_name = {s.name: s for s in tracer.spans}
    assert by_name["screen"].parent_id == by_name["stage1"].span_id
    assert by_name["stage1"].parent_id == by_name["cycle"].span_id
    assert by_name["cycle"].parent_id is None


def test_every_span_in_a_request_shares_one_trace_id(tracer):
    start_trace("abc123")
    with tracer.span("api"):
        with tracer.span("agent"):
            pass
    assert {s.trace_id for s in tracer.spans} == {"abc123"}


def test_an_exception_marks_the_span_and_still_propagates(tracer):
    with pytest.raises(RuntimeError):
        with tracer.span("vendor_call"):
            raise RuntimeError("connection refused")

    span = tracer.spans[0]
    assert span.status == "error"
    assert "connection refused" in span.error


def test_the_waterfall_shows_where_the_time_went(tracer):
    """The whole point of tracing over metrics."""
    start_trace("wf1")
    with tracer.span("cycle"):
        with tracer.span("screen"):
            time.sleep(0.005)
        with tracer.span("analysts"):
            with tracer.span("technical"):
                pass

    rows = tracer.waterfall("wf1")
    assert [r["name"] for r in rows] == ["cycle", "screen", "analysts", "technical"]
    assert [r["depth"] for r in rows] == [0, 1, 1, 2]


def test_events_are_timestamped_within_the_span(tracer):
    with tracer.span("cycle") as span:
        time.sleep(0.005)
        span.event("quorum_reached", analysts=4)

    assert span.events[0]["name"] == "quorum_reached"
    assert span.events[0]["at_ms"] > 0


# ============================================================ O-4 redaction


@pytest.mark.parametrize(
    "key",
    ["password", "api_key", "authorization", "Bearer", "refresh_token",
     "smtp_password", "private_key", "vapid_private_key"],
)
def test_secret_keys_are_redacted(key):
    assert redact(key, "supersecret") == REDACTED


@pytest.mark.parametrize("key", ["email", "phone", "pan", "chat_id", "user_address"])
def test_pii_keys_are_redacted(key):
    assert redact(key, "sensitive") == REDACTED


def test_a_jwt_is_redacted_even_under_an_innocent_key():
    """A value that looks harmless in a test is a bearer token in production."""
    token = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.abcdefghijk"
    assert redact("note", token) == REDACTED


def test_an_api_key_shaped_value_is_redacted():
    assert redact("detail", "sk-abcdefghijklmnopqrstuvwxyz123") == REDACTED


def test_an_email_inside_a_free_text_field_is_redacted():
    assert redact("message", "contact trader@example.com") == REDACTED


def test_ordinary_values_pass_through():
    assert redact("symbol", "TCS") == "TCS"
    assert redact("rsi14", 61.2) == 61.2


def test_nested_structures_are_redacted():
    result = redact("payload", {"symbol": "TCS", "api_key": "secret"})
    assert result["symbol"] == "TCS"
    assert result["api_key"] == REDACTED


def test_long_values_are_truncated():
    result = redact("note", "x" * 500)
    assert "truncated" in result and len(result) < 500


def test_span_attributes_are_redacted_on_the_way_in(tracer):
    with tracer.span("login", user_id="u1", password="hunter2") as span:
        pass
    assert span.attributes["password"] == REDACTED
    assert span.attributes["user_id"] == "u1"


def test_an_error_message_is_redacted_too(tracer):
    with pytest.raises(RuntimeError):
        with tracer.span("auth"):
            raise RuntimeError("failed for trader@example.com")
    assert tracer.spans[0].error == REDACTED


# ============================================================ O-5 cardinality


def test_high_cardinality_values_are_bounded():
    """An attribute allowed unbounded values becomes a metrics explosion."""
    assert bounded("symbol", "TCS") == "TCS"
    assert len(bounded("url", "https://x.com/" + "a" * 200)) <= 64


def test_low_cardinality_values_are_untouched():
    assert bounded("stage", "screen") == "screen"
    assert bounded("count", 42) == 42


# ============================================================ O-3 sampling


def test_errors_are_always_kept_regardless_of_sampling():
    """Sampling away the spans that explain a failure defeats the purpose."""
    tracer = Tracer(sample_rate=0.0)
    for _ in range(20):
        with pytest.raises(RuntimeError):
            with tracer.span("failing"):
                raise RuntimeError("boom")

    assert len(tracer.spans) == 20
    assert tracer.dropped == 0


def test_slow_spans_are_always_kept():
    tracer = Tracer(sample_rate=0.0)
    with tracer.span("slow") as span:
        span.started_at -= (ALWAYS_SAMPLE_ABOVE_MS + 500) / 1000

    assert len(tracer.spans) == 1


def test_ordinary_spans_are_sampled_away():
    tracer = Tracer(sample_rate=0.0)
    for i in range(50):
        with tracer.span(f"fast_{i}"):
            pass
    assert tracer.spans == [] and tracer.dropped == 50


def test_span_storage_is_bounded():
    tracer = Tracer(sample_rate=1.0, max_spans=20)
    for i in range(100):
        with tracer.span(f"s{i}"):
            pass
    assert len(tracer.spans) == 20


# ============================================================ reporting


def test_the_slowest_spans_are_reported(tracer):
    with tracer.span("fast"):
        pass
    with tracer.span("slow"):
        time.sleep(0.02)

    assert tracer.slowest(1)[0]["name"] == "slow"


def test_errors_can_be_listed(tracer):
    with tracer.span("ok"):
        pass
    with pytest.raises(ValueError):
        with tracer.span("bad"):
            raise ValueError("x")

    assert [e["name"] for e in tracer.errors()] == ["bad"]


def test_stats_aggregate_by_operation(tracer):
    for _ in range(3):
        with tracer.span("screen"):
            pass
    with tracer.span("rank"):
        pass

    stats = tracer.stats()
    assert stats["by_operation"]["screen"]["count"] == 3
    assert stats["by_operation"]["rank"]["count"] == 1


def test_empty_stats_are_safe():
    assert Tracer().stats()["spans"] == 0


# ============================================================ O-2 SLOs


def test_every_slo_states_what_it_protects():
    """A threshold without an objective is a number someone picked."""
    for slo in SLOS:
        assert slo.description and slo.target is not None and slo.unit


def test_the_hallucination_rate_is_an_slo():
    names = {s.name for s in SLOS}
    assert "validator_rejection_rate" in names
    assert "undelivered_critical_alerts" in names


def test_a_met_objective_does_not_alert():
    result = evaluate_slos({"cycle_latency_p95": 3200})
    assert result["breached"] == [] and result["alerting"] == []


def test_a_breach_is_reported_before_it_alerts():
    """Between target and alert threshold is a warning, not a page."""
    result = evaluate_slos({"cycle_latency_p95": 6000})
    assert result["breached"] and not result["alerting"]


def test_crossing_the_alert_threshold_pages():
    result = evaluate_slos({"cycle_latency_p95": 9000})
    assert result["alerting"]


def test_one_undelivered_critical_alert_alerts_immediately():
    result = evaluate_slos({"undelivered_critical_alerts": 1})
    assert result["alerting"], "a CRITICAL alert reaching nobody is never acceptable"


def test_unknown_observations_are_ignored():
    assert evaluate_slos({"not_an_slo": 1})["evaluated"] == 0


# ============================================================ OTel bridge


def test_tracing_degrades_rather_than_failing_without_a_collector():
    """Losing tracing must never take the platform down with it."""
    assert configure_otel("") is False


def test_a_missing_sdk_is_reported_not_raised():
    assert configure_otel("http://localhost:4318/v1/traces") in (True, False)


def test_the_trace_id_is_readable_for_log_correlation():
    start_trace("trace-me")
    assert current_trace_id() == "trace-me"
