import unittest

from colony_learning.label_resolver import Observation, RESOLVED, UNRESOLVED, resolve_label
from colony_learning.target_spec import make_spec, prepare_target_spec


class LabelResolverTests(unittest.TestCase):
    def setUp(self):
        self.spec = prepare_target_spec(
            make_spec(instrument="SYNTH", horizon_steps=5, threshold_value=0)
        )

    def _resolve(self, observations, *, decision=10, as_of=20, delay=0):
        spec = prepare_target_spec(
            make_spec(
                instrument="SYNTH",
                horizon_steps=5,
                threshold_value=0,
                max_receipt_delay_steps=delay,
            )
        )
        return resolve_label(
            spec_report=spec,
            decision_index=decision,
            decision_price=100.0,
            observations=observations,
            as_of_index=as_of,
        )

    def test_exact_boundary_observation_resolves(self):
        result = self._resolve([Observation(15, 101.0, 15)])
        self.assertEqual(result.status, RESOLVED)
        self.assertTrue(result.outcome)
        self.assertEqual(result.outcome_index, 15)

    def test_later_price_is_never_substituted(self):
        result = self._resolve([Observation(16, 120.0, 16)])
        self.assertEqual(result.status, UNRESOLVED)
        self.assertEqual(result.reason, "missing_boundary_observation")

    def test_horizon_not_reached_is_unresolved(self):
        result = self._resolve([Observation(15, 101.0, 15)], as_of=14)
        self.assertEqual(result.reason, "horizon_not_reached")

    def test_appreciation_below_threshold_is_a_no(self):
        result = self._resolve([Observation(15, 99.9, 15)])
        self.assertFalse(result.outcome)

    def test_conflicting_observations_stay_unresolved(self):
        result = self._resolve(
            [Observation(15, 101.0, 15), Observation(15, 102.0, 15)]
        )
        self.assertEqual(result.reason, "conflicting_boundary_observation")

    def test_receipt_after_deadline_is_unresolved(self):
        result = self._resolve([Observation(15, 101.0, 16)], delay=0)
        self.assertEqual(result.reason, "receipt_after_deadline")

    def test_declared_receipt_delay_is_honoured(self):
        result = self._resolve([Observation(15, 101.0, 17)], delay=2)
        self.assertEqual(result.status, RESOLVED)
        self.assertEqual(result.available_index, 17)

    def test_threshold_in_basis_points(self):
        spec = prepare_target_spec(
            make_spec(instrument="SYNTH", horizon_steps=5, threshold_value=150)
        )
        below = resolve_label(
            spec_report=spec,
            decision_index=10,
            decision_price=100.0,
            observations=[Observation(15, 101.0, 15)],
            as_of_index=20,
        )
        above = resolve_label(
            spec_report=spec,
            decision_index=10,
            decision_price=100.0,
            observations=[Observation(15, 102.0, 15)],
            as_of_index=20,
        )
        self.assertFalse(below.outcome)
        self.assertTrue(above.outcome)


if __name__ == "__main__":
    unittest.main()
