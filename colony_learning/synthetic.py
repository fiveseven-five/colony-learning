"""Deterministic synthetic market and observation adapter.

Everything the demo needs is generated from a seed with a small linear
congruential generator and an Irwin-Hall normal approximation. The series has a
slow-moving drift plus noise, so a momentum model has a weak, unstable edge -
which is the honest situation most forecasters are in.

No network, no files, no clock.
"""

from __future__ import annotations

from dataclasses import dataclass

from .label_resolver import Observation
from .models import MarketView

__all__ = ["Market", "generate_market"]


class _Rng:
    def __init__(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative int")
        self.state = seed % (2**32)

    def u32(self):
        self.state = (1664525 * self.state + 1013904223) % (2**32)
        return self.state

    def uniform(self):
        return (self.u32() + 0.5) / float(2**32)

    def normal(self):
        # Irwin-Hall: mean 6, variance 1 over twelve uniforms.
        return sum(self.uniform() for _ in range(12)) - 6.0


@dataclass(frozen=True)
class Market:
    closes: tuple

    @property
    def last_index(self):
        return len(self.closes) - 1

    def view(self, index):
        return MarketView(self.closes, index)

    def observation(self, index, receipt_delay=0):
        return Observation(
            observed_index=index,
            price=float(self.closes[index]),
            receipt_index=index + receipt_delay,
        )

    def observations(self, receipt_delay=0):
        return [self.observation(index, receipt_delay) for index in range(len(self.closes))]


def generate_market(seed=20261201, steps=520, drift_persistence=0.94, drift_noise=0.00022, return_noise=0.009):
    """Daily closes with an AR(1) drift and additive Gaussian returns."""
    if steps < 60:
        raise ValueError("need at least 60 steps")
    rng = _Rng(seed)
    drift = 0.0
    closes = [100.0]
    for _ in range(steps):
        drift = drift_persistence * drift + drift_noise * rng.normal()
        shock = return_noise * rng.normal()
        closes.append(closes[-1] * (2.718281828459045 ** (drift + shock)))
    return Market(tuple(closes))
