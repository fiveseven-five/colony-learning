import unittest

from colony_learning.score import ScoreError, base_rate, brier, brier_decomposition, reliability


class BrierTests(unittest.TestCase):
    def test_two_confident_correct_forecasts(self):
        self.assertAlmostEqual(brier([(0.9, True), (0.1, False)]), 0.01, places=12)

    def test_hand_computed_mixed_set(self):
        pairs = [(0.5, True), (0.5, False), (0.0, True), (1.0, False)]
        self.assertAlmostEqual(brier(pairs), 0.625, places=12)

    def test_always_half_is_quarter_for_balanced_outcomes(self):
        pairs = [(0.5, True), (0.5, False), (0.5, True), (0.5, False)]
        self.assertAlmostEqual(brier(pairs), 0.25, places=12)
        self.assertAlmostEqual(base_rate(pairs), 0.5, places=12)

    def test_decomposition_identity(self):
        pairs = [(0.9, True), (0.8, True), (0.3, False), (0.6, True), (0.2, False)]
        report = brier_decomposition(pairs)
        reconstructed = report["reliability"] - report["resolution"] + report["uncertainty"]
        self.assertAlmostEqual(report["brier"], reconstructed, places=12)
        self.assertAlmostEqual(report["identity_residual"], 0.0, places=12)

    def test_reliability_bucket_assignment(self):
        rows = reliability([(0.95, True), (0.91, False), (0.05, False)])
        by_bin = {row["bin"]: row for row in rows}
        self.assertEqual(by_bin[9]["count"], 2)
        self.assertAlmostEqual(by_bin[9]["mean_forecast"], 0.93, places=12)
        self.assertAlmostEqual(by_bin[9]["observed"], 0.5, places=12)
        self.assertEqual(by_bin[0]["count"], 1)
        self.assertEqual(len(rows), 2)

    def test_empty_input_is_refused(self):
        with self.assertRaises(ScoreError):
            brier([])

    def test_out_of_range_probability_is_refused(self):
        with self.assertRaises(ScoreError):
            brier([(1.2, True)])


if __name__ == "__main__":
    unittest.main()
