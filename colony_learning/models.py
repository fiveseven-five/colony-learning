"""Two deliberately simple forecasters, plus the no-lookahead market view.

The point of the demo is the loop around the model, not the model. Both
forecasters are weak and interpretable:

* ``base_rate_probability`` - Laplace-smoothed frequency of "up" among labels
  that were ALREADY available at the decision index.
* ``MomentumLogistic`` - logistic regression on one 20-step momentum feature,
  fitted once on the training window and then frozen.

``MarketView`` is the mechanical no-lookahead guard: it exposes closes up to
``index`` and raises ``LookaheadError`` for anything later.
"""

from __future__ import annotations

import math

__all__ = [
    "LookaheadError",
    "MarketView",
    "base_rate_probability",
    "momentum_feature",
    "MomentumLogistic",
    "sigmoid",
]


class LookaheadError(IndexError):
    """A model asked for a bar that did not exist at its decision time."""


class MarketView:
    def __init__(self, closes, index):
        if type(index) is not int or index < 0 or index >= len(closes):
            raise LookaheadError("view index outside the series")
        self._closes = closes
        self.index = index

    def close(self, index):
        if type(index) is not int:
            raise LookaheadError("index must be int")
        if index > self.index:
            raise LookaheadError(
                "bar {} is after decision index {}".format(index, self.index)
            )
        if index < 0:
            raise LookaheadError("negative index")
        return self._closes[index]

    def window(self, length):
        if length < 1 or length > self.index + 1:
            raise LookaheadError("window exceeds visible history")
        return self._closes[self.index - length + 1 : self.index + 1]

    def __len__(self):
        return self.index + 1


def base_rate_probability(outcomes):
    """Laplace-smoothed up-rate; 0.5 when nothing has resolved yet."""
    wins = sum(1 for outcome in outcomes if outcome)
    total = len(outcomes)
    return (wins + 1.0) / (total + 2.0)


def momentum_feature(view, window=20):
    """Trailing return over ``window`` steps, visible at the decision index."""
    if view.index < window:
        return 0.0
    past = view.close(view.index - window)
    now = view.close(view.index)
    return now / past - 1.0


def sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exponent = math.exp(z)
    return exponent / (1.0 + exponent)


class MomentumLogistic:
    """One-feature logistic model with train-only standardization."""

    def __init__(self, window=20, l2=1.0, learning_rate=0.5, steps=800):
        self.window = window
        self.l2 = l2
        self.learning_rate = learning_rate
        self.steps = steps
        self.weights = None
        self.mean = 0.0
        self.scale = 1.0

    def _standardize(self, raw):
        return (raw - self.mean) / self.scale

    def fit(self, features, labels):
        if len(features) != len(labels) or len(features) < 2:
            raise ValueError("fit needs paired features and labels")
        if len({label for label in labels}) < 2:
            raise ValueError("fit needs both outcomes present")
        self.mean = math.fsum(features) / len(features)
        variance = math.fsum((value - self.mean) ** 2 for value in features) / len(features)
        self.scale = math.sqrt(variance)
        if self.scale == 0.0:
            self.scale = 1.0
        weights = [0.0, 0.0]
        for _ in range(self.steps):
            grad = [0.0, 0.0]
            for raw, label in zip(features, labels):
                x1 = self._standardize(raw)
                probability = sigmoid(weights[0] + weights[1] * x1)
                error = probability - float(label)
                grad[0] += error
                grad[1] += error * x1
            size = float(len(features))
            weights[0] -= self.learning_rate * (grad[0] / size)
            weights[1] -= self.learning_rate * (grad[1] / size + self.l2 * weights[1] / size)
        self.weights = weights
        return self

    def predict_feature(self, raw):
        if self.weights is None:
            raise ValueError("model is not fitted")
        return sigmoid(self.weights[0] + self.weights[1] * self._standardize(raw))

    def predict(self, view):
        return self.predict_feature(momentum_feature(view, self.window))
