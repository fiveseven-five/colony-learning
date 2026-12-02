import unittest

from colony_learning.label_resolver import UNRESOLVED, resolve_label
from colony_learning.models import LookaheadError, MarketView, momentum_feature
from colony_learning.synthetic import Market, generate_market
from colony_learning.target_spec import make_spec, prepare_target_spec


class NoLookaheadTests(unittest.TestCase):
    def test_view_refuses_a_bar_after_the_decision(self):
        view = MarketView(tuple(range(1, 51)), 30)
        self.assertEqual(view.close(30), 31)
        with self.assertRaises(LookaheadError):
            view.close(31)
        with self.assertRaises(LookaheadError):
            view.close(-1)

    def test_forecast_is_identical_when_the_future_changes(self):
        prefix = [100.0 + index * 0.1 for index in range(31)]
        future_a = prefix + [200.0] * 10
        future_b = prefix + [50.0] * 10
        view_a = MarketView(tuple(future_a), 30)
        view_b = MarketView(tuple(future_b), 30)
        self.assertEqual(momentum_feature(view_a), momentum_feature(view_b))

    def test_window_cannot_include_the_future(self):
        view = MarketView(tuple(range(1, 51)), 5)
        with self.assertRaises(LookaheadError):
            view.window(10)
        self.assertEqual(len(view.window(6)), 6)

    def test_label_cannot_be_resolved_before_the_horizon(self):
        spec = prepare_target_spec(make_spec(instrument="SYNTH", horizon_steps=5))
        market = generate_market(seed=3, steps=60)
        result = resolve_label(
            spec_report=spec,
            decision_index=50,
            decision_price=float(market.closes[50]),
            observations=market.observations(),
            as_of_index=52,
        )
        self.assertEqual(result.status, UNRESOLVED)
        self.assertEqual(result.reason, "horizon_not_reached")

    def test_market_view_is_a_read_only_projection(self):
        market = Market(tuple(float(value) for value in range(1, 41)))
        view = market.view(20)
        self.assertEqual(view.close(0), 1.0)
        self.assertEqual(len(view), 21)


if __name__ == "__main__":
    unittest.main()
