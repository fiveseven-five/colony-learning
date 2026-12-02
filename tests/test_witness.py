import unittest

from colony_learning.publication_witness import Journal, WitnessError, verify_journal
from colony_learning.target_spec import make_spec, prepare_target_spec


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.spec = prepare_target_spec(make_spec(instrument="SYNTH", horizon_steps=5))
        self.journal = Journal(stream_id=self.spec["stream_id"])

    def _open(self, decision=10, probability=0.4):
        return self.journal.append_open(
            model_id="model-a",
            decision_index=decision,
            horizon_steps=5,
            probability=probability,
            target_spec_id=self.spec["target_spec_id"],
        )

    def _seal_and_label(self, record_id, decision=10):
        self.journal.seal()
        return self.journal.append_label(
            record_id=record_id,
            outcome=True,
            outcome_index=decision + 5,
            available_index=decision + 5,
        )

    def test_chain_verifies_after_seal_and_label(self):
        record_id = self._open()
        self._seal_and_label(record_id)
        report = self.journal.verify()
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["opens"], 1)
        self.assertEqual(report["labels"], 1)

    def test_no_forecast_can_be_added_after_seal(self):
        self._open()
        self.journal.seal()
        with self.assertRaises(WitnessError):
            self._open(decision=11)

    def test_no_label_can_be_added_before_seal(self):
        record_id = self._open()
        with self.assertRaises(WitnessError):
            self.journal.append_label(
                record_id=record_id,
                outcome=True,
                outcome_index=15,
                available_index=15,
            )

    def test_label_must_resolve_after_the_decision(self):
        record_id = self._open()
        self.journal.seal()
        with self.assertRaises(WitnessError):
            self.journal.append_label(
                record_id=record_id,
                outcome=True,
                outcome_index=15,
                available_index=10,
            )

    def test_wrong_horizon_is_refused(self):
        record_id = self._open()
        self.journal.seal()
        with self.assertRaises(WitnessError):
            self.journal.append_label(
                record_id=record_id,
                outcome=True,
                outcome_index=16,
                available_index=16,
            )

    def test_duplicate_label_is_refused(self):
        record_id = self._open()
        self._seal_and_label(record_id)
        with self.assertRaises(WitnessError):
            self.journal.append_label(
                record_id=record_id,
                outcome=False,
                outcome_index=15,
                available_index=15,
            )

    def test_tampering_is_detected(self):
        record_id = self._open()
        self._seal_and_label(record_id)
        records = list(self.journal.records())
        records[0]["probability"] = 0.99
        report = verify_journal(records, stream_id=self.spec["stream_id"])
        self.assertFalse(report["ok"])
        self.assertIn("record_hash_mismatch", report["problems"])

    def test_rehashed_record_still_breaks_the_chain(self):
        record_id = self._open()
        self._seal_and_label(record_id)
        records = list(self.journal.records())
        del records[0]["record_hash"]
        report = verify_journal(records, stream_id=self.spec["stream_id"])
        self.assertFalse(report["ok"])


if __name__ == "__main__":
    unittest.main()
