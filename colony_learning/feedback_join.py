"""Join sealed forecasts to resolved labels, then split by time without leakage.

Two separate jobs, deliberately kept apart:

1. ``join_records`` turns OPEN+LABEL pairs into experience records. It refuses a
   label whose horizon or availability contradicts its forecast.
2. ``select`` assigns each record to train, holdout or purged. A row whose
   decision is at or before the cutoff but whose label resolves after it spans
   the boundary and is PURGED, never pooled on either side.

The 15-field record is the only shape that leaves this module.
"""

from __future__ import annotations

from .canonical import is_int

__all__ = [
    "JoinError",
    "EXPERIENCE_KEYS",
    "build_experience",
    "join_records",
    "select",
]

EXPERIENCE_KEYS = frozenset(
    {
        "experience_id",
        "target_spec_id",
        "stream_id",
        "model_id",
        "environment_id",
        "policy_version",
        "instrument",
        "source",
        "profile_id",
        "decision_index",
        "horizon_end_index",
        "outcome_available_index",
        "forecast_probability",
        "outcome_positive",
        "evidence_eligible",
    }
)


class JoinError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def build_experience(
    *,
    experience_id,
    target_spec_id,
    stream_id,
    model_id,
    environment_id,
    policy_version,
    instrument,
    source,
    profile_id,
    decision_index,
    horizon_end_index,
    outcome_available_index,
    forecast_probability,
    outcome_positive,
    evidence_eligible=True,
):
    return {
        "experience_id": experience_id,
        "target_spec_id": target_spec_id,
        "stream_id": stream_id,
        "model_id": model_id,
        "environment_id": environment_id,
        "policy_version": policy_version,
        "instrument": instrument,
        "source": source,
        "profile_id": profile_id,
        "decision_index": decision_index,
        "horizon_end_index": horizon_end_index,
        "outcome_available_index": outcome_available_index,
        "forecast_probability": forecast_probability,
        "outcome_positive": outcome_positive,
        "evidence_eligible": evidence_eligible,
    }


def join_records(
    *,
    journal,
    spec_report,
    environment_id,
    policy_version,
    source,
    profile_id,
):
    """Join every OPEN record to the label appended for it.

    Forecasts whose label is missing stay in ``unresolved`` and never enter a
    score. A label that contradicts its forecast raises: that is a witness bug,
    not a data gap.
    """
    spec = spec_report["spec"]
    labels = journal.labels()
    records = []
    unresolved = []
    for open_record in journal.opens():
        record_id = open_record["record_hash"]
        label = labels.get(record_id)
        if label is None:
            unresolved.append({"record_id": record_id, "reason": "missing_label"})
            continue
        if label["outcome_index"] != open_record["decision_index"] + spec["horizon_steps"]:
            raise JoinError("label_horizon_mismatch")
        if label["available_index"] <= open_record["decision_index"]:
            raise JoinError("label_not_after_decision")
        if open_record["probability"] is None:
            unresolved.append({"record_id": record_id, "reason": "missing_probability"})
            continue
        records.append(
            build_experience(
                experience_id=record_id,
                target_spec_id=open_record["target_spec_id"],
                stream_id=open_record["stream_id"],
                model_id=open_record["model_id"],
                environment_id=environment_id,
                policy_version=policy_version,
                instrument=spec["instrument"],
                source=source,
                profile_id=profile_id,
                decision_index=open_record["decision_index"],
                horizon_end_index=label["outcome_index"],
                outcome_available_index=label["available_index"],
                forecast_probability=open_record["probability"],
                outcome_positive=label["outcome"],
            )
        )
    records.sort(key=lambda record: (record["decision_index"], record["model_id"]))
    return {"records": records, "unresolved": unresolved, "counts": {"joined": len(records)}}


def select(records, *, model_id, train_cutoff_index, evaluation_as_of_index):
    """Split one model's records into train / holdout / purged / excluded.

    Exclusion order matches the accepted summarizer: model mismatch, evidence
    flag, unresolved-or-future, missing forecast or outcome, then the time
    split. First match counts the row exactly once.
    """
    excluded = {
        "model": 0,
        "evidence_ineligible": 0,
        "unresolved_or_future": 0,
        "missing_forecast_or_outcome": 0,
        "purged_across_cutoff": 0,
    }
    train = []
    holdout = []
    for record in records:
        if record["model_id"] != model_id:
            excluded["model"] += 1
        elif not record["evidence_eligible"]:
            excluded["evidence_ineligible"] += 1
        elif (
            record["outcome_available_index"] is None
            or record["outcome_available_index"] > evaluation_as_of_index
        ):
            excluded["unresolved_or_future"] += 1
        elif (
            record["forecast_probability"] is None
            or record["outcome_positive"] is None
        ):
            excluded["missing_forecast_or_outcome"] += 1
        elif record["outcome_available_index"] <= train_cutoff_index:
            train.append(record)
        elif record["decision_index"] > train_cutoff_index:
            holdout.append(record)
        else:
            # decision <= cutoff < availability <= as_of: the label arrives
            # after the boundary and cannot be known to the training fit.
            excluded["purged_across_cutoff"] += 1
    train.sort(key=lambda record: record["decision_index"])
    holdout.sort(key=lambda record: record["decision_index"])
    return {
        "model_id": model_id,
        "train": train,
        "holdout": holdout,
        "train_cutoff_index": train_cutoff_index,
        "excluded": excluded,
        "counts": {
            "train": len(train),
            "holdout": len(holdout),
            "purged": excluded["purged_across_cutoff"],
        },
    }


def assert_no_leakage(split):
    """Raise if any row crosses the declared boundary."""
    cutoff = split["train_cutoff_index"]
    for record in split["train"]:
        if record["outcome_available_index"] > cutoff:
            raise JoinError("training_label_after_cutoff")
    for record in split["holdout"]:
        if record["decision_index"] <= cutoff:
            raise JoinError("holdout_decision_not_after_cutoff")
    train_ids = {record["experience_id"] for record in split["train"]}
    holdout_ids = {record["experience_id"] for record in split["holdout"]}
    if train_ids & holdout_ids:
        raise JoinError("train_holdout_overlap")
    return True
