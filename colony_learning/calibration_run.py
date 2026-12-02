"""Archive a calibration run: one content-addressed report, published atomically.

A run report is the durable answer to "what did the loop believe, on what
evidence, at this point in time?". It carries the split boundary, sample counts,
the candidate's parameter digest, the incumbent comparison, and an authority
block in which every promotion flag is False. ``publish`` writes with
tmp-file + hard-link so a reader never sees a half-written report.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .canonical import CanonicalError, digest

__all__ = ["RunError", "build_report", "publish", "read"]

VERSION = "calibration-run-v1"


class RunError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def build_report(
    *,
    prospective,
    policy_version,
    code_revision,
    preregistration_id,
    target_spec_id,
):
    if prospective["status"] == "fitted":
        candidate = prospective["candidate"]
        metrics = {
            "incumbent_brier": prospective["incumbent_brier"],
            "candidate_brier": candidate["calibrated_brier"],
            "candidate_raw_brier": candidate["raw_brier"],
            "calibration_delta": candidate["calibration_delta"],
            "candidate_minus_incumbent": candidate["calibrated_brier"]
            - prospective["incumbent_brier"],
        }
        split = {
            "train_cutoff_index": prospective["plan"]["train_cutoff"],
            "holdout_start": prospective["plan"]["holdout_start"],
            "train_samples": prospective["train_samples"],
            "holdout_samples": prospective["holdout_samples"],
            "purged": prospective["purged"],
            "embargo_steps": prospective["plan"]["embargo_steps"],
        }
        parameters_digest = candidate["params_digest"]
    else:
        metrics = None
        split = None
        parameters_digest = None
    report = {
        "version": VERSION,
        "status": prospective["status"],
        "reason": prospective["reason"],
        "policy_version": policy_version,
        "code_revision": code_revision,
        "preregistration_id": preregistration_id,
        "target_spec_id": target_spec_id,
        "split": split,
        "metrics": metrics,
        "parameters_digest": parameters_digest,
        "authority": {
            "promotion_authorized": False,
            "trade_authorized": False,
            "policy_learning_authorized": False,
        },
    }
    report["run_id"] = digest("calibration-run", report)
    return report


def publish(root, report):
    """Atomically publish one report under its run id. Never overwrites."""
    try:
        digest("calibration-run", {key: value for key, value in report.items() if key != "run_id"})
    except (CanonicalError, TypeError):
        raise RunError("invalid_report") from None
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    target = path / (report["run_id"] + ".json")
    text = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="ascii", dir=str(path), prefix=".tmp-", delete=False
    )
    try:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        try:
            os.link(handle.name, target)
        except FileExistsError:
            return target
    finally:
        try:
            os.unlink(handle.name)
        except FileNotFoundError:
            pass
    return target


def read(root, run_id):
    if type(run_id) is not str or len(run_id) != 64:
        raise RunError("invalid_run_id")
    raw = (Path(root) / (run_id + ".json")).read_text(encoding="ascii")
    report = json.loads(raw)
    if report.get("run_id") != run_id or report.get("version") != VERSION:
        raise RunError("run_mismatch")
    return report
