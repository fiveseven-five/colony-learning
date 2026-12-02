import unittest
from dataclasses import replace

from colony_learning.gate import GatePolicy, decide

FIT_IDS = ["fit-{}".format(index) for index in range(100)]
HOLDOUT_IDS = ["hold-{}".format(index) for index in range(50)]


def policy(**overrides):
    values = {"target_brier": 0.18, "min_margin": 0.002, "min_holdout": 30}
    values.update(overrides)
    return GatePolicy(**values)


def evaluate(candidate_brier, incumbent_brier=0.180, **overrides):
    return decide(
        candidate_brier=candidate_brier,
        incumbent_brier=incumbent_brier,
        holdout_samples=len(HOLDOUT_IDS),
        policy=policy(**overrides),
        fit_ids=FIT_IDS,
        holdout_ids=HOLDOUT_IDS,
        target_spec_id="c" * 64,
    )


class GateTests(unittest.TestCase):
    def test_worse_candidate_is_refused(self):
        decision = evaluate(0.190)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.status, "refused")
        check = {item["name"]: item for item in decision.checks}
        self.assertFalse(check["beats_incumbent_by_margin"]["passed"])

    def test_better_but_not_by_the_declared_margin_is_refused(self):
        decision = evaluate(0.1790)
        self.assertFalse(decision.approved)
        check = {item["name"]: item for item in decision.checks}
        self.assertTrue(check["meets_target"]["passed"])
        self.assertFalse(check["beats_incumbent_by_margin"]["passed"])

    def test_clear_of_incumbent_but_above_target_is_refused(self):
        decision = evaluate(0.1775, target_brier=0.176)
        check = {item["name"]: item for item in decision.checks}
        self.assertTrue(check["beats_incumbent_by_margin"]["passed"])
        self.assertFalse(check["meets_target"]["passed"])
        self.assertFalse(decision.approved)

    def test_both_conditions_pass_and_still_requires_a_human(self):
        decision = evaluate(0.1770)
        self.assertTrue(decision.approved)
        self.assertEqual(decision.status, "approved_pending_human")
        self.assertTrue(decision.human_approval_required)
        self.assertFalse(decision.auto_promote)
        self.assertTrue(decision.paper_only)

    def test_holdout_too_small_is_refused(self):
        decision = decide(
            candidate_brier=0.17,
            incumbent_brier=0.18,
            holdout_samples=5,
            policy=policy(),
            fit_ids=FIT_IDS,
            holdout_ids=HOLDOUT_IDS,
            target_spec_id="c" * 64,
        )
        self.assertFalse(decision.approved)

    def test_overlapping_fit_and_holdout_is_refused(self):
        decision = decide(
            candidate_brier=0.17,
            incumbent_brier=0.18,
            holdout_samples=50,
            policy=policy(),
            fit_ids=["same-id"],
            holdout_ids=["same-id"],
            target_spec_id="c" * 64,
        )
        self.assertFalse(decision.approved)

    def test_paper_only_cannot_be_flipped_by_a_caller(self):
        decision = evaluate(0.1770)
        with self.assertRaises((ValueError, TypeError)):
            replace(decision, paper_only=False)
        with self.assertRaises((ValueError, TypeError)):
            replace(decision, auto_promote=True)

    def test_reasons_are_always_rendered(self):
        decision = evaluate(0.190)
        self.assertTrue(any("FAIL" in line for line in decision.lines()))
        self.assertTrue(any("no model is replaced" in line for line in decision.lines()))


if __name__ == "__main__":
    unittest.main()
