"""A small, honest calibration candidate: fixed 10-bin Laplace map.

This is the piece that answers "is the model's probability itself trustworthy?".
It is not a new forecaster and not a weight update. It is a monotone-free bin
map fitted on an earlier window:

    rate[bin] = (wins + 1) / (count + 2)        Laplace / Beta(1, 1)

An empty bin returns the RAW probability rather than a fabricated 0.5. The map
is fitted once on training records and then frozen; ``fit_ids`` records exactly
which experiences shaped it so the gate can prove the holdout never did.
"""

from __future__ import annotations

import math

from .canonical import digest, is_int

__all__ = [
    "CandidateError",
    "BIN_COUNT",
    "PROTOCOL_VERSION",
    "MIN_TRAIN_SAMPLES",
    "MIN_HOLDOUT_SAMPLES",
    "bin_index",
    "fit_bin_map",
    "calibrated_probability",
    "fit_and_score",
    "params_digest",
]

BIN_COUNT = 10
PROTOCOL_VERSION = "bin-map-v1"
MIN_TRAIN_SAMPLES = 20
MIN_HOLDOUT_SAMPLES = 10
EMPTY_BIN_FALLBACK = "raw_probability"

_PARAM_KEYS = frozenset(
    {"protocol_version", "bin_count", "bin_edges", "counts", "wins", "rates", "empty_bin_fallback"}
)


class CandidateError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def bin_index(probability):
    index = int(probability * BIN_COUNT)
    return min(max(index, 0), BIN_COUNT - 1)


def _pairs(records):
    pairs = []
    for record in records:
        probability = record["forecast_probability"]
        outcome = record["outcome_positive"]
        if type(probability) is not float or not math.isfinite(probability):
            raise CandidateError("invalid_probability")
        if not 0.0 <= probability <= 1.0:
            raise CandidateError("probability_out_of_range")
        if type(outcome) is not bool:
            raise CandidateError("invalid_outcome")
        pairs.append((probability, outcome))
    return pairs


def fit_bin_map(train_records):
    """Fit the fixed bin map. Refuses a sample too small to fit at all."""
    pairs = _pairs(train_records)
    if len(pairs) < MIN_TRAIN_SAMPLES:
        raise CandidateError("insufficient_train_samples")
    counts = [0] * BIN_COUNT
    wins = [0] * BIN_COUNT
    for probability, outcome in pairs:
        index = bin_index(probability)
        counts[index] += 1
        wins[index] += int(outcome)
    rates = [None if count == 0 else (win + 1.0) / (count + 2.0) for count, win in zip(counts, wins)]
    return {
        "protocol_version": PROTOCOL_VERSION,
        "bin_count": BIN_COUNT,
        "bin_edges": [index / BIN_COUNT for index in range(BIN_COUNT + 1)],
        "counts": counts,
        "wins": wins,
        "rates": rates,
        "empty_bin_fallback": EMPTY_BIN_FALLBACK,
    }


def _validate_params(params):
    if type(params) is not dict or set(params) != _PARAM_KEYS:
        raise CandidateError("invalid_parameter_shape")
    if params["protocol_version"] != PROTOCOL_VERSION:
        raise CandidateError("unsupported_protocol")
    if params["empty_bin_fallback"] != EMPTY_BIN_FALLBACK:
        raise CandidateError("unsupported_empty_bin_fallback")
    if not is_int(params["bin_count"], BIN_COUNT, BIN_COUNT):
        raise CandidateError("invalid_bin_count")
    edges = params["bin_edges"]
    if type(edges) is not list or len(edges) != BIN_COUNT + 1:
        raise CandidateError("invalid_bin_edges")
    for index, edge in enumerate(edges):
        if type(edge) is not float or edge != index / BIN_COUNT:
            raise CandidateError("invalid_bin_edges")
    counts, wins, rates = params["counts"], params["wins"], params["rates"]
    if not all(type(value) is list and len(value) == BIN_COUNT for value in (counts, wins, rates)):
        raise CandidateError("invalid_bin_vectors")
    for count, win, rate in zip(counts, wins, rates):
        if not is_int(count, 0, 4096) or not is_int(win, 0, count):
            raise CandidateError("invalid_bin_counts")
        if count == 0:
            if rate is not None:
                raise CandidateError("non_null_rate_for_empty_bin")
        else:
            expected = (win + 1.0) / (count + 2.0)
            if type(rate) is not float or not math.isfinite(rate) or rate != expected:
                raise CandidateError("rate_does_not_match_counts")


def calibrated_probability(params, probability):
    """Map a raw probability through the frozen bin table."""
    _validate_params(params)
    if type(probability) is not float or not math.isfinite(probability):
        raise CandidateError("invalid_probability")
    if not 0.0 <= probability <= 1.0:
        raise CandidateError("probability_out_of_range")
    index = bin_index(probability)
    rate = params["rates"][index]
    if rate is None:
        return probability
    return rate


def params_digest(params):
    _validate_params(params)
    return digest("calibration-parameters", params)


def fit_and_score(train_records, holdout_records):
    """Fit on train, score the raw and calibrated holdout against the label."""
    if len(holdout_records) < MIN_HOLDOUT_SAMPLES:
        raise CandidateError("insufficient_holdout_samples")
    params = fit_bin_map(train_records)
    rows = []
    for record in holdout_records:
        raw = record["forecast_probability"]
        calibrated = calibrated_probability(params, raw)
        outcome = float(record["outcome_positive"])
        rows.append((raw, calibrated, outcome))
    raw_brier = math.fsum((raw - outcome) ** 2 for raw, _, outcome in rows) / len(rows)
    calibrated_brier = math.fsum((cal - outcome) ** 2 for _, cal, outcome in rows) / len(rows)
    return {
        "params": params,
        "params_digest": params_digest(params),
        "fit_ids": tuple(sorted(record["experience_id"] for record in train_records)),
        "holdout_ids": tuple(sorted(record["experience_id"] for record in holdout_records)),
        "train_samples": len(train_records),
        "holdout_samples": len(rows),
        "raw_brier": raw_brier,
        "calibrated_brier": calibrated_brier,
        "calibration_delta": calibrated_brier - raw_brier,
    }
