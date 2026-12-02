"""Proper scoring rules and reliability tables.

Brier is the primary score because it is a Brier score: a probability forecast
of a binary event, scored by squared error, with a known decomposition into

    Brier = reliability - resolution + uncertainty

Reliability is what a calibration map can improve. Resolution is what a better
model can improve. Uncertainty belongs to the problem, not the forecaster. The
decomposition is reported with every run so a lower Brier cannot be mistaken
for better calibration when it is really a different base rate.
"""

from __future__ import annotations

import math

__all__ = [
    "ScoreError",
    "brier",
    "reliability",
    "brier_decomposition",
    "base_rate",
]

BIN_COUNT = 10


class ScoreError(ValueError):
    pass


def _pairs(pairs):
    checked = []
    for probability, outcome in pairs:
        if type(probability) is not float or not math.isfinite(probability):
            raise ScoreError("probability must be a finite float")
        if not 0.0 <= probability <= 1.0:
            raise ScoreError("probability must be in [0, 1]")
        if type(outcome) is not bool:
            raise ScoreError("outcome must be a bool")
        checked.append((probability, outcome))
    if not checked:
        raise ScoreError("no scored pairs")
    return checked


def brier(pairs):
    """Mean squared error of probability forecasts. Compensated summation."""
    checked = _pairs(pairs)
    total = math.fsum((probability - float(outcome)) ** 2 for probability, outcome in checked)
    return total / len(checked)


def base_rate(pairs):
    checked = _pairs(pairs)
    return math.fsum(float(outcome) for _, outcome in checked) / len(checked)


def _bin_index(probability):
    index = int(probability * BIN_COUNT)
    return min(max(index, 0), BIN_COUNT - 1)


def reliability(pairs, bins=BIN_COUNT):
    """Per-bin count, mean forecast, observed frequency and gap."""
    checked = _pairs(pairs)
    counts = [0] * bins
    forecast_sums = [0.0] * bins
    win_sums = [0] * bins
    for probability, outcome in checked:
        index = min(int(probability * bins), bins - 1)
        counts[index] += 1
        forecast_sums[index] += probability
        win_sums[index] += int(outcome)
    rows = []
    for index in range(bins):
        if counts[index] == 0:
            continue
        mean_forecast = forecast_sums[index] / counts[index]
        observed = win_sums[index] / counts[index]
        rows.append(
            {
                "bin": index,
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "count": counts[index],
                "mean_forecast": mean_forecast,
                "observed": observed,
                "gap": mean_forecast - observed,
            }
        )
    return rows


def brier_decomposition(pairs, bins=BIN_COUNT):
    checked = _pairs(pairs)
    n = len(checked)
    observed_rate = math.fsum(float(outcome) for _, outcome in checked) / n
    uncertainty = observed_rate * (1.0 - observed_rate)
    rows = reliability(checked, bins=bins)
    reliability_term = math.fsum(
        (row["count"] / n) * (row["mean_forecast"] - row["observed"]) ** 2 for row in rows
    )
    resolution_term = math.fsum(
        (row["count"] / n) * (row["observed"] - observed_rate) ** 2 for row in rows
    )
    score = brier(checked)
    return {
        "brier": score,
        "reliability": reliability_term,
        "resolution": resolution_term,
        "uncertainty": uncertainty,
        "identity_residual": score - (reliability_term - resolution_term + uncertainty),
        "bins": rows,
    }
