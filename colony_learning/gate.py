"""The promotion gate: a candidate replaces an incumbent only if it earns it.

Three conditions, all declared before the holdout is scored:

1. the candidate's holdout Brier beats the incumbent's by at least ``min_margin``;
2. the candidate's holdout Brier is at or below ``target_brier``;
3. the holdout is large enough and disjoint from every row that fitted the map.

Passing does not promote anything. This module has no path that sets a live
model: ``paper_only`` and ``human_approval_required`` are fixed fields, and
``auto_promote`` is always False. A human reads the reasons and decides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["GateError", "GatePolicy", "GateDecision", "decide"]


class GateError(ValueError):
    pass


@dataclass(frozen=True)
class GatePolicy:
    target_brier: float
    min_margin: float
    min_holdout: int
    declared_context: str = "declared before holdout evaluation"

    def __post_init__(self):
        if type(self.target_brier) is not float or not math.isfinite(self.target_brier):
            raise GateError("invalid_target_brier")
        if type(self.min_margin) is not float or not math.isfinite(self.min_margin) or self.min_margin < 0.0:
            raise GateError("invalid_min_margin")
        if type(self.min_holdout) is not int or self.min_holdout < 1:
            raise GateError("invalid_min_holdout")


@dataclass(frozen=True)
class GateDecision:
    approved: bool
    status: str
    candidate_brier: float
    incumbent_brier: float
    target_brier: float
    min_margin: float
    checks: tuple
    reasons: tuple
    # Fixed, not constructor parameters: no caller can flip these.
    paper_only: bool = field(default=True, init=False)
    auto_promote: bool = field(default=False, init=False)
    human_approval_required: bool = field(default=True, init=False)

    def lines(self):
        return list(self.reasons) + [
            "paper_only={} auto_promote={} human_approval_required={}".format(
                self.paper_only, self.auto_promote, self.human_approval_required
            )
        ]


def _check(name, passed, detail):
    return {"name": name, "passed": bool(passed), "detail": detail}


def decide(
    *,
    candidate_brier,
    incumbent_brier,
    holdout_samples,
    policy,
    fit_ids,
    holdout_ids,
    target_spec_id,
):
    """Evaluate the declared gate. No side effects, no promotion path."""
    if type(policy) is not GatePolicy:
        raise GateError("invalid_policy")
    if type(target_spec_id) is not str or len(target_spec_id) != 64:
        raise GateError("invalid_target_spec_id")
    finite = (
        type(candidate_brier) is float
        and type(incumbent_brier) is float
        and math.isfinite(candidate_brier)
        and math.isfinite(incumbent_brier)
    )
    if not finite:
        raise GateError("non_finite_score")
    fit_ids = frozenset(fit_ids)
    holdout_ids = frozenset(holdout_ids)

    checks = []
    checks.append(
        _check(
            "holdout_size",
            holdout_samples >= policy.min_holdout,
            "holdout rows={} minimum={}".format(holdout_samples, policy.min_holdout),
        )
    )
    checks.append(
        _check(
            "fit_holdout_disjoint",
            fit_ids.isdisjoint(holdout_ids),
            "fit rows={} holdout rows={} overlap={}".format(
                len(fit_ids), len(holdout_ids), len(fit_ids & holdout_ids)
            ),
        )
    )
    required = incumbent_brier - policy.min_margin
    checks.append(
        _check(
            "beats_incumbent_by_margin",
            candidate_brier <= required,
            "candidate={:.5f} incumbent={:.5f} required<={:.5f} margin={:.5f}".format(
                candidate_brier, incumbent_brier, required, policy.min_margin
            ),
        )
    )
    checks.append(
        _check(
            "meets_target",
            candidate_brier <= policy.target_brier,
            "candidate={:.5f} target={:.5f}".format(candidate_brier, policy.target_brier),
        )
    )

    approved = all(check["passed"] for check in checks)
    reasons = []
    for check in checks:
        reasons.append(
            "[{}] {}: {}".format(
                "PASS" if check["passed"] else "FAIL", check["name"], check["detail"]
            )
        )
    if approved:
        reasons.append(
            "Decision: candidate qualifies. It is NOT promoted automatically; "
            "a human must approve a paper experiment."
        )
        status = "approved_pending_human"
    else:
        reasons.append(
            "Decision: candidate refused. The incumbent stays; no model is replaced."
        )
        status = "refused"

    return GateDecision(
        approved=approved,
        status=status,
        candidate_brier=candidate_brier,
        incumbent_brier=incumbent_brier,
        target_brier=policy.target_brier,
        min_margin=policy.min_margin,
        checks=tuple(checks),
        reasons=tuple(reasons),
    )
