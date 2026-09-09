"""Metrics and structured logging (spec NFR-601 to NFR-603, P7).

Dependency-free so it always runs; the text output is Prometheus exposition
format, so a real scrape works without adding a client library.

The metric that matters most here is `alphadesk_validator_rejection_rate` — the
share of model claims the validator threw away. It turns "does it hallucinate?"
from a hope into a number on a dashboard.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

correlation_id: ContextVar[str] = ContextVar("correlation_id", default="-")

BUCKETS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000)


@dataclass
class Histogram:
    name: str
    help: str
    counts: dict[float, int] = field(default_factory=lambda: {b: 0 for b in BUCKETS})
    total: float = 0.0
    n: int = 0

    def observe(self, value_ms: float) -> None:
        self.total += value_ms
        self.n += 1
        for bucket in BUCKETS:
            if value_ms <= bucket:
                self.counts[bucket] += 1

    def quantile(self, q: float) -> float:
        """Bucket-interpolated quantile — good enough for a latency budget."""
        if self.n == 0:
            return 0.0
        target = q * self.n
        for bucket in BUCKETS:
            if self.counts[bucket] >= target:
                return float(bucket)
        return float(BUCKETS[-1])

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else 0.0


class Metrics:
    def __init__(self) -> None:
        self.counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self.gauges: dict[tuple[str, tuple], float] = {}
        self.histograms: dict[str, Histogram] = {}
        self._help: dict[str, str] = {}

    @staticmethod
    def _key(labels: dict[str, str] | None) -> tuple:
        return tuple(sorted((labels or {}).items()))

    def inc(self, name: str, value: float = 1.0, help: str = "", **labels: str) -> None:
        self.counters[(name, self._key(labels))] += value
        self._help.setdefault(name, help)

    def gauge(self, name: str, value: float, help: str = "", **labels: str) -> None:
        self.gauges[(name, self._key(labels))] = value
        self._help.setdefault(name, help)

    def observe(self, name: str, value_ms: float, help: str = "") -> None:
        if name not in self.histograms:
            self.histograms[name] = Histogram(name, help)
            self._help.setdefault(name, help)
        self.histograms[name].observe(value_ms)

    @contextmanager
    def timer(self, name: str, help: str = ""):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, (time.perf_counter() - started) * 1000, help)

    # ------------------------------------------------------------------ output

    def render(self) -> str:
        lines: list[str] = []

        def _labels(key: tuple) -> str:
            return "{" + ",".join(f'{k}="{v}"' for k, v in key) + "}" if key else ""

        emitted: set[str] = set()
        for (name, key), value in sorted(self.counters.items()):
            if name not in emitted:
                lines.append(f"# HELP {name} {self._help.get(name, '')}")
                lines.append(f"# TYPE {name} counter")
                emitted.add(name)
            lines.append(f"{name}{_labels(key)} {value}")

        for (name, key), value in sorted(self.gauges.items()):
            if name not in emitted:
                lines.append(f"# HELP {name} {self._help.get(name, '')}")
                lines.append(f"# TYPE {name} gauge")
                emitted.add(name)
            lines.append(f"{name}{_labels(key)} {value}")

        for name, hist in sorted(self.histograms.items()):
            lines.append(f"# HELP {name} {self._help.get(name, '')}")
            lines.append(f"# TYPE {name} histogram")
            for bucket in BUCKETS:
                lines.append(f'{name}_bucket{{le="{bucket}"}} {hist.counts[bucket]}')
            lines.append(f'{name}_bucket{{le="+Inf"}} {hist.n}')
            lines.append(f"{name}_sum {hist.total}")
            lines.append(f"{name}_count {hist.n}")

        return "\n".join(lines) + "\n"

    def snapshot(self) -> dict[str, Any]:
        """Human-readable view for the API and the console."""
        return {
            "counters": {
                f"{n}{dict(k) if k else ''}": v for (n, k), v in sorted(self.counters.items())
            },
            "gauges": {
                f"{n}{dict(k) if k else ''}": v for (n, k), v in sorted(self.gauges.items())
            },
            "latency_ms": {
                name: {
                    "count": h.n, "mean": round(h.mean, 1),
                    "p50": h.quantile(0.5), "p95": h.quantile(0.95), "p99": h.quantile(0.99),
                }
                for name, h in sorted(self.histograms.items())
            },
        }

    def reset(self) -> None:
        self.counters.clear()
        self.gauges.clear()
        self.histograms.clear()


metrics = Metrics()


# --------------------------------------------------------------------- logging


class JsonFormatter(logging.Formatter):
    """NFR-603: structured logs carrying the correlation id."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "correlation_id": correlation_id.get(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        return json.dumps(payload)


def configure_logging(level: str = "INFO", json_output: bool = False) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if json_output
        else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def new_correlation_id() -> str:
    cid = uuid.uuid4().hex[:12]
    correlation_id.set(cid)
    return cid


# --------------------------------------------------------------------- helpers

def record_cycle(result) -> None:
    """One place that knows which cycle numbers are worth watching."""
    metrics.inc("alphadesk_cycles_total", help="Analysis cycles run")
    metrics.gauge(
        "alphadesk_picks_published", len(result.picks), help="Picks in the latest run"
    )
    metrics.gauge("alphadesk_screened", result.screened, help="Symbols passing stage 1")
    metrics.gauge("alphadesk_ranked", result.ranked, help="Symbols passing stage 2")
    metrics.gauge(
        "alphadesk_validator_rejection_rate",
        float(result.agent_stats.get("validator_rejection_rate", 0.0)),
        help="Share of model claims rejected by the evidence validator",
    )
    metrics.gauge(
        "alphadesk_degraded", 1.0 if result.degraded else 0.0, help="Cycle ran degraded"
    )
    for stage, ms in result.stage_timings_ms.items():
        metrics.observe(f"alphadesk_stage_{stage}_ms", ms, help=f"Latency of {stage}")

    total = sum(result.stage_timings_ms.values())
    metrics.observe("alphadesk_cycle_total_ms", total, help="End-to-end cycle latency")

    for agent in result.agent_stats.get("timed_out", []):
        metrics.inc("alphadesk_agent_timeouts_total", agent=agent, help="Analyst deadline misses")
    for agent in result.agent_stats.get("failed", []):
        metrics.inc("alphadesk_agent_failures_total", agent=agent, help="Analyst failures")
