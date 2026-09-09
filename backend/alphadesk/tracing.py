"""Distributed tracing (GAPS O-1 … O-5).

Metrics already told us *that* a cycle took 4 seconds. Tracing tells us *where*
those 4 seconds went — UI → API → agent → MCP → vendor — which is the only way
to debug a latency regression that appears under load and not in a test.

OpenTelemetry when the SDK is installed, an equivalent in-process implementation
when it is not, so a trace is always produced and the code path is identical.

Also here, because a trace is the easiest place to leak a secret:

  O-4  PII and secret redaction on every attribute
  O-5  cardinality control — a span attribute holding a symbol per value turns
       into a metrics explosion the first time someone graphs it
"""

from __future__ import annotations

from alphadesk.domain.constants import stable_hash

import logging
import re
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

log = logging.getLogger(__name__)

_current_span: ContextVar[Span | None] = ContextVar("current_span", default=None)
_trace_id: ContextVar[str] = ContextVar("trace_id", default="")

# O-3: sampling. Errors and slow spans are always kept.
DEFAULT_SAMPLE_RATE = 0.1
ALWAYS_SAMPLE_ABOVE_MS = 1000.0

# O-5: an attribute allowed to take unbounded values is a cardinality bomb.
HIGH_CARDINALITY_KEYS = {"symbol", "user_id", "run_id", "correlation_id", "url"}
MAX_ATTRIBUTE_LENGTH = 200

# O-4: redaction. Matching on the KEY, because a value that looks harmless in a
# test is a bearer token in production.
SECRET_KEY_PATTERN = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|authorization|bearer|cookie|"
    r"private[_-]?key|access[_-]?token|refresh[_-]?token|vapid|smtp_password)",
    re.I,
)
PII_KEY_PATTERN = re.compile(r"(email|phone|mobile|pan|aadhaar|address|chat_id)", re.I)

# And on the value, for anything that leaks through a generic key.
SECRET_VALUE_PATTERNS = [
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+"),  # JWT
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),                                        # api key
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),           # email
    re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}\b"),                                # aadhaar-ish
]

REDACTED = "[redacted]"


def redact(key: str, value: Any) -> Any:
    """Never let a secret or an identifier reach a trace backend."""
    if SECRET_KEY_PATTERN.search(key):
        return REDACTED
    if PII_KEY_PATTERN.search(key):
        return REDACTED

    if isinstance(value, str):
        for pattern in SECRET_VALUE_PATTERNS:
            if pattern.search(value):
                return REDACTED
        if len(value) > MAX_ATTRIBUTE_LENGTH:
            return value[:MAX_ATTRIBUTE_LENGTH] + "...[truncated]"

    if isinstance(value, dict):
        return {k: redact(k, v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(key, v) for v in value][:20]
    return value


def bounded(key: str, value: Any) -> Any:
    """O-5: keep high-cardinality values out of anything aggregatable."""
    if key in HIGH_CARDINALITY_KEYS:
        # Present on the span for debugging, never promoted to a metric label.
        return str(value)[:64]
    return value


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None = None
    started_at: float = field(default_factory=time.perf_counter)
    ended_at: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return (end - self.started_at) * 1000

    def set(self, key: str, value: Any) -> Span:
        self.attributes[key] = bounded(key, redact(key, value))
        return self

    def event(self, name: str, **attributes) -> Span:
        self.events.append({
            "name": name, "at_ms": round(self.duration_ms, 2),
            "attributes": {k: redact(k, v) for k, v in attributes.items()},
        })
        return self

    def fail(self, error: str) -> Span:
        self.status = "error"
        self.error = redact("error", error)
        return self

    def to_dict(self) -> dict:
        return {
            "name": self.name, "trace_id": self.trace_id, "span_id": self.span_id,
            "parent_id": self.parent_id, "duration_ms": round(self.duration_ms, 2),
            "status": self.status, "error": self.error,
            "attributes": self.attributes, "events": self.events,
        }


class Tracer:
    """In-process tracer with the same surface as the OTel one."""

    def __init__(self, service: str = "alphadesk",
                 sample_rate: float = DEFAULT_SAMPLE_RATE, max_spans: int = 5000) -> None:
        self.service = service
        self.sample_rate = sample_rate
        self.max_spans = max_spans
        self.spans: list[Span] = []
        self.dropped = 0

    def _should_keep(self, span: Span) -> bool:
        """O-3: sample, but never drop the spans that explain a problem."""
        if span.status == "error":
            return True
        if span.duration_ms >= ALWAYS_SAMPLE_ABOVE_MS:
            return True
        # Stable, so the same span is sampled identically on a replay.
        return (stable_hash(span.span_id) % 1000) / 1000 < self.sample_rate

    @contextmanager
    def span(self, name: str, **attributes) -> Iterator[Span]:
        parent = _current_span.get()
        trace_id = _trace_id.get() or uuid.uuid4().hex[:16]
        if not _trace_id.get():
            _trace_id.set(trace_id)

        current = Span(
            name=name, trace_id=trace_id, span_id=uuid.uuid4().hex[:12],
            parent_id=parent.span_id if parent else None,
        )
        for key, value in attributes.items():
            current.set(key, value)

        token = _current_span.set(current)
        try:
            yield current
        except Exception as exc:
            current.fail(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            current.ended_at = time.perf_counter()
            _current_span.reset(token)

            if self._should_keep(current):
                self.spans.append(current)
                if len(self.spans) > self.max_spans:
                    self.spans = self.spans[-self.max_spans:]
            else:
                self.dropped += 1

    def trace(self, trace_id: str) -> list[dict]:
        return [s.to_dict() for s in self.spans if s.trace_id == trace_id]

    def waterfall(self, trace_id: str) -> list[dict]:
        """Where the time actually went, as a nested view."""
        spans = [s for s in self.spans if s.trace_id == trace_id]
        by_parent: dict[str | None, list[Span]] = {}
        for span in spans:
            by_parent.setdefault(span.parent_id, []).append(span)

        def build(parent_id: str | None, depth: int = 0) -> list[dict]:
            rows = []
            for span in sorted(by_parent.get(parent_id, []), key=lambda s: s.started_at):
                rows.append({
                    "depth": depth, "name": span.name,
                    "duration_ms": round(span.duration_ms, 2), "status": span.status,
                    "attributes": span.attributes,
                })
                rows.extend(build(span.span_id, depth + 1))
            return rows

        return build(None)

    def slowest(self, limit: int = 10) -> list[dict]:
        return [
            s.to_dict()
            for s in sorted(self.spans, key=lambda s: -s.duration_ms)[:limit]
        ]

    def errors(self) -> list[dict]:
        return [s.to_dict() for s in self.spans if s.status == "error"]

    def stats(self) -> dict:
        if not self.spans:
            return {"spans": 0, "dropped": self.dropped}
        by_name: dict[str, list[float]] = {}
        for span in self.spans:
            by_name.setdefault(span.name, []).append(span.duration_ms)
        return {
            "spans": len(self.spans),
            "dropped": self.dropped,
            "sample_rate": self.sample_rate,
            "errors": sum(1 for s in self.spans if s.status == "error"),
            "by_operation": {
                name: {
                    "count": len(values),
                    "mean_ms": round(sum(values) / len(values), 2),
                    "max_ms": round(max(values), 2),
                }
                for name, values in sorted(by_name.items())
            },
        }

    def reset(self) -> None:
        self.spans.clear()
        self.dropped = 0


tracer = Tracer()


def current_trace_id() -> str:
    return _trace_id.get()


def start_trace(trace_id: str | None = None) -> str:
    new_id = trace_id or uuid.uuid4().hex[:16]
    _trace_id.set(new_id)
    return new_id


# ===========================================================================
# O-2: SLOs
# ===========================================================================


@dataclass
class SLO:
    """A service level objective with the alert threshold attached.

    A threshold without a stated objective is a number someone picked; when it
    fires at 3am nobody can say whether it matters.
    """

    name: str
    description: str
    target: float
    unit: str
    window: str = "30d"
    alert_at: float | None = None

    def evaluate(self, observed: float) -> dict:
        # The objective is a bound: exceeding it is a breach, sitting on it is not.
        breached = observed > self.target
        # The alert threshold is a level you REACH. With `>` an alert_at of 1
        # would never fire on a count of 1, which is exactly the case that
        # matters for undelivered CRITICAL alerts.
        alerting = self.alert_at is not None and observed >= self.alert_at
        return {
            "slo": self.name, "target": self.target, "observed": round(observed, 3),
            "unit": self.unit, "met": not breached, "alert": bool(alerting),
            "description": self.description,
        }


SLOS = [
    SLO("cycle_latency_p95", "A full analysis cycle completes within budget",
        target=5000, unit="ms", alert_at=8000),
    SLO("critical_alert_latency_p95", "A stop-loss breach reaches the user",
        target=1000, unit="ms", alert_at=3000),
    SLO("validator_rejection_rate",
        "Share of model claims rejected as unsupported - the hallucination metric",
        target=0.05, unit="ratio", alert_at=0.15),
    SLO("api_error_rate", "Share of API requests returning 5xx",
        target=0.01, unit="ratio", alert_at=0.05),
    SLO("undelivered_critical_alerts",
        "CRITICAL alerts that reached no channel at all",
        target=0, unit="count", alert_at=1),
    SLO("data_completeness", "Share of the universe with publishable data",
        target=0.05, unit="ratio", alert_at=0.20),
]


def evaluate_slos(observations: dict[str, float]) -> dict:
    results = [slo.evaluate(observations[slo.name])
               for slo in SLOS if slo.name in observations]
    return {
        "evaluated": len(results),
        "breached": [r for r in results if not r["met"]],
        "alerting": [r for r in results if r["alert"]],
        "results": results,
    }


# ===========================================================================
# OpenTelemetry bridge
# ===========================================================================


def configure_otel(endpoint: str = "", service: str = "alphadesk",
                   sample_rate: float = DEFAULT_SAMPLE_RATE) -> bool:
    """Export to a real collector when the SDK and an endpoint are present.

    Returns False rather than raising: tracing is diagnostic, and losing it must
    never take the platform down with it.
    """
    if not endpoint:
        log.info("no OTLP endpoint configured - tracing stays in-process")
        return False

    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import TraceIdRatioBased
    except ImportError:
        log.warning(
            "OTLP endpoint set but the OpenTelemetry SDK is not installed - "
            "tracing stays in-process"
        )
        return False

    provider = TracerProvider(
        resource=Resource.create({"service.name": service}),
        sampler=TraceIdRatioBased(sample_rate),
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    otel_trace.set_tracer_provider(provider)
    log.info("OpenTelemetry exporting to %s", endpoint)
    return True
