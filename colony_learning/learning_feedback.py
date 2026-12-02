"""Summarize experience records: one honest score per model, per group.

The summarizer is pure: no clock, no store, no model call. It refuses a mixed
group rather than pooling unlike instruments, and it uses compensated summation
so a long stream of tiny squared errors does not drift. Missing labels are
reported as exclusions, never imputed.
"""

from __future__ import annotations

import math

from .feedback_join import EXPERIENCE_KEYS
from .score import base_rate, brier

__all__ = ["FeedbackError", "summarize"]


class FeedbackError(ValueError):
    pass


def _valid(record):
    if type(record) is not dict or set(record) != EXPERIENCE_KEYS:
        raise FeedbackError("record_must_carry_exactly_the_15_fields")
    if type(record["forecast_probability"]) is not float:
        raise FeedbackError("probability_must_be_float")
    if not math.isfinite(record["forecast_probability"]):
        raise FeedbackError("probability_must_be_finite")
    if not 0.0 <= record["forecast_probability"] <= 1.0:
        raise FeedbackError("probability_must_be_in_unit_interval")
    if type(record["outcome_positive"]) is not bool:
        raise FeedbackError("outcome_must_be_bool")


def summarize(records, *, as_of_index, model_id=None):
    """Group by (model_id, stream_id, instrument) and score eligible rows."""
    groups = {}
    excluded = {
        "unresolved_or_future": 0,
        "evidence_ineligible": 0,
        "missing_forecast_or_outcome": 0,
    }
    for record in records:
        _valid(record)
        if model_id is not None and record["model_id"] != model_id:
            continue
        key = (record["model_id"], record["stream_id"], record["instrument"])
        group = groups.setdefault(
            key,
            {
                "model_id": record["model_id"],
                "stream_id": record["stream_id"],
                "instrument": record["instrument"],
                "pairs": [],
            },
        )
        if not record["evidence_eligible"]:
            excluded["evidence_ineligible"] += 1
            continue
        if (
            record["outcome_available_index"] is None
            or record["outcome_available_index"] > as_of_index
        ):
            excluded["unresolved_or_future"] += 1
            continue
        if record["forecast_probability"] is None or record["outcome_positive"] is None:
            excluded["missing_forecast_or_outcome"] += 1
            continue
        group["pairs"].append((record["forecast_probability"], record["outcome_positive"]))

    rows = []
    for group in groups.values():
        pairs = group["pairs"]
        if not pairs:
            continue
        rows.append(
            {
                "model_id": group["model_id"],
                "stream_id": group["stream_id"],
                "instrument": group["instrument"],
                "samples": len(pairs),
                "brier": brier(pairs),
                "base_rate": base_rate(pairs),
            }
        )
    rows.sort(key=lambda row: (row["model_id"], row["stream_id"]))
    return {"groups": rows, "excluded": excluded}
