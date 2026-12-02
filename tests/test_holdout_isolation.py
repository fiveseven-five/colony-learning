import unittest

from colony_learning import calibration_candidate as candidate
from colony_learning.feedback_join import (
    JoinError,
    assert_no_leakage,
    build_experience,
    select,
)


def make_record(index, *, model="candidate", probability=0.4, outcome=True, available=None, eligible=True):
    available = index + 5 if available is None else available
    return build_experience(
        experience_id="exp|{}|{}".format(model, index),
        target_spec_id="a" * 64,
        stream_id="b" * 64,
        model_id=model,
        environment_id="synthetic-demo",
        policy_version="demo-policy-v1",
        instrument="SYNTH",
        source="synthetic:daily-close",
        profile_id="demo",
        decision_index=index,
        horizon_end_index=index + 5,
        outcome_available_index=available,
        forecast_probability=probability,
        outcome_positive=outcome,
        evidence_eligible=eligible,
    )


class HoldoutIsolationTests(unittest.TestCase):
    def test_row_spanning_the_cutoff_is_purged(self):
        records = [
            make_record(10),               # label resolves before cutoff
            make_record(98, available=101),  # decision before cutoff, label after
            make_record(110),              # decision after cutoff
        ]
        split = select(records, model_id="candidate", train_cutoff_index=100, evaluation_as_of_index=120)
        self.assertEqual(split["counts"]["train"], 1)
        self.assertEqual(split["counts"]["holdout"], 1)
        self.assertEqual(split["counts"]["purged"], 1)
        self.assertEqual(split["train"][0]["decision_index"], 10)
        self.assertEqual(split["holdout"][0]["decision_index"], 110)
        self.assertTrue(assert_no_leakage(split))

    def test_unresolved_rows_are_excluded_not_purged(self):
        records = [make_record(10, available=130)]
        split = select(records, model_id="candidate", train_cutoff_index=100, evaluation_as_of_index=120)
        self.assertEqual(split["excluded"]["unresolved_or_future"], 1)
        self.assertEqual(split["counts"]["train"], 0)

    def test_leakage_check_rejects_a_crossing_row(self):
        bad = {
            "train_cutoff_index": 100,
            "train": [make_record(10, available=105)],
            "holdout": [],
        }
        with self.assertRaises(JoinError):
            assert_no_leakage(bad)

    def test_holdout_labels_never_change_the_fit(self):
        train = [make_record(index, probability=0.2 + (index % 4) * 0.1) for index in range(5, 65)]
        holdout = [make_record(index, probability=0.3 + (index % 3) * 0.1) for index in range(70, 90)]
        original = candidate.fit_and_score(train, holdout)
        flipped = [dict(record, outcome_positive=not record["outcome_positive"]) for record in holdout]
        perturbed = candidate.fit_and_score(train, flipped)
        self.assertEqual(original["params_digest"], perturbed["params_digest"])
        self.assertNotEqual(original["calibrated_brier"], perturbed["calibrated_brier"])

    def test_fit_ids_and_holdout_ids_are_disjoint(self):
        train = [make_record(index) for index in range(5, 65)]
        holdout = [make_record(index) for index in range(70, 90)]
        result = candidate.fit_and_score(train, holdout)
        self.assertTrue(set(result["fit_ids"]).isdisjoint(result["holdout_ids"]))


if __name__ == "__main__":
    unittest.main()
