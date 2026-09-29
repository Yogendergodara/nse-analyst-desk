"""The learning pass: evaluate the model out of sample, roll back or retrain (GAPS 8.3, 8.4).

`algo/mlops.py` holds the pieces - drift detection, the factor-only -> shadow ->
candidate -> champion ladder, rollback - and nothing called them; "automatic retrain"
was a command that did not exist. This is the driver, run from `alphadesk nightly`.

Scheduling is deliberately external. Training is CPU-bound and can take a long time;
running it inside the API process would stall requests. The *decision* - is the model
still working, should it be retrained - is automatic; *when the job runs* is cron's.
"""

from __future__ import annotations

import asyncio
import logging
import pathlib
from datetime import datetime, timezone
from typing import Callable

from alphadesk.algo.mlops import (
    MIN_EVAL_SAMPLES, DriftReport, MLOpsLoop, Stage,
)
from alphadesk.config import settings

log = logging.getLogger(__name__)

Predictor = Callable[[list[dict]], list[float | None]]


def _when(row: dict) -> datetime | None:
    value = row.get("decided_at") or row.get("checked_at")
    if value is None:
        return None
    if not isinstance(value, datetime):
        value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _champion_predictor(model_dir: str | pathlib.Path) -> Predictor | None:
    from alphadesk.algo.ranker import MLRanker

    ranker = MLRanker(str(model_dir))
    if not ranker.load():
        return None
    return lambda rows: ranker.predict([r["features"] for r in rows])


async def run_ml_pass(
    store, model_dir: str | pathlib.Path | None = None,
    predict: Predictor | None = None, now: datetime | None = None,
) -> dict:
    """One pass over the outcomes recorded so far. Never raises on thin data."""
    model_dir = model_dir or settings.model_dir
    now = now or datetime.now(timezone.utc)

    outcomes = await store.get_outcomes()
    rows = [o for o in outcomes if o.get("features")]

    loop = MLOpsLoop(model_dir)
    stage_before = loop.state.stage
    trained_at = loop.state.trained_at

    if predict is None:
        predict = _champion_predictor(model_dir)

    # Out of sample only: a row decided before the model was trained is one it was
    # fitted to, and scoring it measures memory, not skill.
    oos = [r for r in rows if trained_at and (w := _when(r)) is not None and w > trained_at]

    predictions: list[float] = []
    labels: list[bool] = []
    if predict is not None and oos:
        for row, p in zip(oos, predict(oos)):
            if p is not None:                 # "cannot say" is not a prediction
                predictions.append(p)
                labels.append(bool(row.get("hit_target")))

    report = DriftReport(checked_at=now, samples=len(predictions), insufficient=True)
    rolled_back = None
    if len(predictions) >= MIN_EVAL_SAMPLES:
        if loop.state.stage is Stage.SHADOW:
            loop.observe_shadow(predictions, labels)
        report = loop.evaluate(predictions, labels)
        if report.severity == "severe" and loop.state.stage in (Stage.CANDIDATE, Stage.CHAMPION):
            rolled_back = loop.rollback(report.reasons[0])

    retrain, why = loop.should_retrain(report, len(rows), trained_at, now)
    trained = None
    if retrain:
        log.info("retraining: %s", why)
        trained = await asyncio.to_thread(loop.run, rows)

    return {
        "rows": len(rows),
        "out_of_sample": len(oos),
        "evaluated": len(predictions),
        "stage_before": stage_before.value,
        "stage_after": loop.state.stage.value,
        "drift": report.to_dict() if predictions else None,
        "rolled_back": rolled_back,
        "retrain": {"decision": retrain, "why": why, "result": trained},
    }
