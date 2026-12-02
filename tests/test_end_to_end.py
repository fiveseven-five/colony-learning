import unittest

from colony_learning.runner import run_demo


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_demo(verbose=False)

    def test_witness_chain_is_valid(self):
        witness = self.result.witness
        self.assertTrue(witness["ok"], witness["problems"])
        self.assertEqual(witness["opens"], witness["labels"])

    def test_every_forecast_has_a_matching_label(self):
        records = self.result.records
        self.assertEqual(len(records), self.result.witness["opens"])
        for record in records:
            self.assertGreater(record["outcome_available_index"], record["decision_index"])
            self.assertEqual(
                record["horizon_end_index"],
                record["decision_index"] + self.result.spec["horizon_steps"],
            )

    def test_split_is_chronological_and_disjoint(self):
        plan = self.result.plan
        for record in self.result.records:
            if record["model_id"] != "momentum-logistic":
                continue
            if record["outcome_available_index"] <= plan["train_cutoff"]:
                self.assertLess(record["decision_index"], plan["holdout_start"])
            elif record["decision_index"] >= plan["holdout_start"]:
                self.assertGreater(record["decision_index"], plan["train_cutoff"])

    def test_gate_refuses_this_candidate_and_never_promotes(self):
        decision = self.result.gate
        self.assertEqual(decision.status, "refused")
        self.assertFalse(decision.approved)
        self.assertTrue(decision.paper_only)
        self.assertFalse(decision.auto_promote)
        self.assertTrue(decision.human_approval_required)
        self.assertFalse(self.result.run["authority"]["promotion_authorized"])

    def test_reported_scores_agree_with_the_recorded_run(self):
        run = self.result.run
        self.assertEqual(run["status"], "fitted")
        self.assertAlmostEqual(
            run["metrics"]["incumbent_brier"], self.result.incumbent_holdout_brier, places=12
        )
        self.assertAlmostEqual(
            run["metrics"]["candidate_brier"],
            self.result.holdout_groups["momentum-logistic"]["brier"],
            places=12,
        )

    def test_the_demo_is_deterministic(self):
        again = run_demo(verbose=False)
        self.assertEqual(self.result.seal_id, again.seal_id)
        self.assertEqual(self.result.run["run_id"], again.run["run_id"])
        self.assertAlmostEqual(
            self.result.gate.candidate_brier, again.gate.candidate_brier, places=12
        )
        self.assertAlmostEqual(
            self.result.gate.incumbent_brier, again.gate.incumbent_brier, places=12
        )

    def test_train_and_holdout_are_both_scored(self):
        self.assertGreater(self.result.prospective["train_samples"], 0)
        self.assertGreater(self.result.prospective["holdout_samples"], 0)
        self.assertGreater(self.result.holdout_groups["base-rate"]["samples"], 0)


if __name__ == "__main__":
    unittest.main()
