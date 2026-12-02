"""Prospective calibration: a chronological holdout with a purged embargo.

The split is fixed before the candidate is fitted:

* the last ``holdout_steps`` complete decision days are held out;
* an ``embargo_steps`` gap sits immediately before them;
* training keeps only rows whose LABEL resolves by the cutoff;
* a row whose decision precedes the cutoff but whose label resolves after it is
  purged, not assigned to either side.

A stream with too few complete days gets an explicit ``insufficient_evidence``
reason. The split is never relaxed to make a candidate look fittable.
"""

from __future__ import annotations

from . import calibration_candidate as candidate
from .feedback_join import assert_no_leakage, select
from .score import brier

__all__ = [
    "ProspectiveError",
    "HELDOUT_STEPS",
    "EMBARGO_STEPS",
    "plan_split",
    "evaluate",
    "run",
]

HELDOUT_STEPS = 60
EMBARGO_STEPS = 1


class ProspectiveError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def plan_split(records, *, as_of_index, holdout_steps=HELDOUT_STEPS, embargo_steps=EMBARGO_STEPS):
    """Fix the boundary from complete days only."""
    if type(as_of_index) is not int or as_of_index < 0:
        raise ProspectiveError("invalid_as_of_index")
    if holdout_steps < candidate.MIN_HOLDOUT_SAMPLES:
        raise ProspectiveError("holdout_too_small")
    complete = sorted(
        {
            record["decision_index"]
            for record in records
            if record["outcome_available_index"] is not None
            and record["outcome_available_index"] <= as_of_index
        }
    )
    if len(complete) < holdout_steps + embargo_steps + 1:
        return {
            "status": "insufficient_evidence",
            "reason": "minimum_complete_days_not_met",
            "complete_days": len(complete),
        }
    holdout_start = complete[-holdout_steps]
    train_cutoff = holdout_start - embargo_steps
    return {
        "status": "planned",
        "reason": "ok",
        "complete_days": len(complete),
        "holdout_start": holdout_start,
        "train_cutoff": train_cutoff,
        "holdout_steps": holdout_steps,
        "embargo_steps": embargo_steps,
        "first_day": complete[0],
        "last_day": complete[-1],
    }


def evaluate(
    plan,
    records,
    *,
    candidate_model_id,
    incumbent_model_id,
):
    """Fit the candidate on train and score it against the incumbent on holdout."""
    if plan["status"] != "planned":
        return {"status": "insufficient_evidence", "reason": plan["reason"], "plan": plan}
    split = select(
        records,
        model_id=candidate_model_id,
        train_cutoff_index=plan["train_cutoff"],
        evaluation_as_of_index=plan["last_day"],
    )
    assert_no_leakage(split)
    if len(split["train"]) < candidate.MIN_TRAIN_SAMPLES:
        return {
            "status": "insufficient_evidence",
            "reason": "minimum_train_rows_not_met",
            "split": split,
            "plan": plan,
        }
    if len(split["holdout"]) < candidate.MIN_HOLDOUT_SAMPLES:
        return {
            "status": "insufficient_evidence",
            "reason": "minimum_holdout_rows_not_met",
            "split": split,
            "plan": plan,
        }
    fit = candidate.fit_and_score(split["train"], split["holdout"])

    incumbent_split = select(
        records,
        model_id=incumbent_model_id,
        train_cutoff_index=plan["train_cutoff"],
        evaluation_as_of_index=plan["last_day"],
    )
    assert_no_leakage(incumbent_split)
    incumbent_pairs = [
        (record["forecast_probability"], record["outcome_positive"])
        for record in incumbent_split["holdout"]
    ]
    if not incumbent_pairs:
        return {
            "status": "insufficient_evidence",
            "reason": "no_incumbent_holdout_rows",
            "split": split,
            "plan": plan,
        }
    incumbent_brier = brier(incumbent_pairs)

    return {
        "status": "fitted",
        "reason": "ok",
        "plan": plan,
        "split": split,
        "candidate": fit,
        "incumbent_brier": incumbent_brier,
        "holdout_samples": len(split["holdout"]),
        "train_samples": len(split["train"]),
        "purged": split["excluded"]["purged_across_cutoff"],
    }


def run(records, *, as_of_index, candidate_model_id, incumbent_model_id, **kwargs):
    plan = plan_split(records, as_of_index=as_of_index, **kwargs)
    return evaluate(
        plan,
        records,
        candidate_model_id=candidate_model_id,
        incumbent_model_id=incumbent_model_id,
    )
