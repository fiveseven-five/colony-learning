"""Label resolution: one observation, at the horizon, never a later price.

The rule is deliberately narrow. For a decision at index ``d`` and a horizon of
``h`` steps, the label may use ONLY an observation whose ``observed_index`` is
exactly ``d + h``. A price from ``d + h + 1`` is not a late label; it is a
different question. Receipt delay is tolerated only up to the spec's declared
limit, and every failure is returned as an explicit unresolved code rather than
a guess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .canonical import is_int
from .target_spec import TargetSpecError, prepare_target_spec

__all__ = ["LabelError", "Observation", "Resolution", "resolve_label"]

RESOLVED = "resolved"
UNRESOLVED = "unresolved"


class LabelError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Observation:
    """A single recorded close, with the index at which it became available."""

    observed_index: int
    price: float
    receipt_index: int

    def __post_init__(self):
        if not is_int(self.observed_index, 0, 10**12):
            raise LabelError("invalid_observed_index")
        if type(self.price) is not float or not math.isfinite(self.price) or self.price <= 0.0:
            raise LabelError("invalid_price")
        if not is_int(self.receipt_index, 0, 10**12):
            raise LabelError("invalid_receipt_index")


@dataclass(frozen=True)
class Resolution:
    status: str
    reason: str
    horizon_end_index: int
    outcome_index: int
    outcome: bool
    available_index: int
    price: float


def _unresolved(reason, horizon_end, as_of_index):
    return Resolution(
        status=UNRESOLVED,
        reason=reason,
        horizon_end_index=horizon_end,
        outcome_index=horizon_end,
        outcome=False,
        available_index=as_of_index,
        price=0.0,
    )


def resolve_label(*, spec_report, decision_index, decision_price, observations, as_of_index):
    """Resolve one forecast's label from observations available at ``as_of_index``.

    ``decision_price`` is the close the question is measured from. It must be a
    positive finite float. Unresolved is a normal outcome, not an exception:
    callers keep the forecast out of training and scoring.
    """
    try:
        spec = prepare_target_spec(spec_report["spec"])["spec"]
    except (KeyError, TypeError, TargetSpecError):
        raise LabelError("invalid_spec_report") from None
    if not is_int(decision_index, 0, 10**12):
        raise LabelError("invalid_decision_index")
    if type(decision_price) is not float or not math.isfinite(decision_price) or decision_price <= 0.0:
        raise LabelError("invalid_decision_price")
    if not is_int(as_of_index, 0, 10**12):
        raise LabelError("invalid_as_of_index")

    horizon_end = decision_index + spec["horizon_steps"]
    if horizon_end > as_of_index:
        return _unresolved("horizon_not_reached", horizon_end, as_of_index)

    boundary = [
        observation
        for observation in observations
        if observation.observed_index == horizon_end
    ]
    if not boundary:
        return _unresolved("missing_boundary_observation", horizon_end, as_of_index)
    prices = {observation.price for observation in boundary}
    if len(prices) != 1:
        return _unresolved("conflicting_boundary_observation", horizon_end, as_of_index)

    chosen = min(boundary, key=lambda observation: observation.receipt_index)
    deadline = horizon_end + spec["max_receipt_delay_steps"]
    if chosen.receipt_index > deadline:
        return _unresolved("receipt_after_deadline", horizon_end, as_of_index)
    if chosen.receipt_index > as_of_index:
        return _unresolved("receipt_not_yet_available", horizon_end, as_of_index)

    change_bps = (chosen.price / decision_price - 1.0) * 10_000.0
    if spec["relation"] == "ge":
        outcome = change_bps >= spec["threshold_value"]
    else:
        outcome = change_bps > spec["threshold_value"]
    return Resolution(
        status=RESOLVED,
        reason="ok",
        horizon_end_index=horizon_end,
        outcome_index=horizon_end,
        outcome=bool(outcome),
        available_index=chosen.receipt_index,
        price=chosen.price,
    )
