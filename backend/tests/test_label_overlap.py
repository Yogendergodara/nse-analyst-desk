"""Overlapping labels must not be counted as independent samples (GAPS M-2).

A one-month call on TCS today and another three days later share nearly all of their
outcome path. Trained on as two rows, the sample size is inflated and every AUC
interval is too narrow. `mlops.deduplicate_overlapping` existed with no caller.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from alphadesk.algo.training import FEATURES, MIN_TRAINING_SAMPLES, RankerTrainer, dedupe_for_training

T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _row(symbol, day, bucket="1m", **extra):
    return {"symbol": symbol, "horizon_bucket": bucket, "hit_target": True,
            "checked_at": (T0 + timedelta(days=day)).isoformat(),
            "features": {f: 0.0 for f in FEATURES}, **extra}


def test_a_second_call_inside_the_horizon_on_the_same_symbol_is_dropped():
    rows = [_row("TCS", 0), _row("TCS", 3), _row("TCS", 10)]
    kept, report = dedupe_for_training(rows)
    assert [r["checked_at"][:10] for r in kept] == ["2025-01-01"]
    assert report["dropped"] == 2


def test_independent_labels_are_all_kept():
    """The null: nothing overlaps, so nothing may be removed."""
    rows = [_row("TCS", 0), _row("TCS", 45), _row("INFY", 0), _row("INFY", 40)]
    kept, report = dedupe_for_training(rows)
    assert len(kept) == 4 and report["dropped"] == 0


def test_the_window_is_the_rows_own_horizon():
    """A 1-week label and a 1-month label overlap differently."""
    short = dedupe_for_training([_row("TCS", 0, "1w"), _row("TCS", 10, "1w")])[0]
    long_ = dedupe_for_training([_row("TCS", 0, "1m"), _row("TCS", 10, "1m")])[0]
    assert len(short) == 2 and len(long_) == 1


def test_rows_with_no_symbol_are_kept_and_reported_not_guessed_at():
    """Treating 'no symbol' as one symbol would collapse the whole dataset."""
    rows = [{**_row("X", i), "symbol": None} for i in range(5)]
    kept, report = dedupe_for_training(rows)
    assert len(kept) == 5 and report["unassessed"] == 5 and report["dropped"] == 0


def test_training_counts_effective_samples_and_refuses_when_there_are_too_few(tmp_path):
    """500 daily calls on one stock look like a dataset and are about 17 samples."""
    rows = [_row("TCS", d) for d in range(MIN_TRAINING_SAMPLES + 100)]
    report = RankerTrainer(tmp_path).train(rows)

    assert report.trained is False
    assert report.overlap_dropped > 0
    assert report.samples < MIN_TRAINING_SAMPLES
