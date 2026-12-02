import unittest

from colony_learning.data_honesty import (
    HonestyError,
    build_stamp,
    is_mixed_history,
    validate_stamp,
)


def stamp(**overrides):
    values = {
        "venue": "venue-a",
        "symbol": "SYNTH",
        "label": "recorded",
        "writer_version": 2,
        "observed_ms": 1000,
        "received_ms": 1042,
        "cadence_s": 1.0,
    }
    values.update(overrides)
    return build_stamp(**values)


class DataHonestyTests(unittest.TestCase):
    def test_unknown_label_is_refused_not_defaulted(self):
        with self.assertRaises(HonestyError):
            stamp(label="estimated")
        with self.assertRaises(HonestyError):
            stamp(label=None)

    def test_receipt_before_observation_is_refused(self):
        with self.assertRaises(HonestyError):
            stamp(observed_ms=1000, received_ms=999)

    def test_mixed_writer_history_is_surfaced(self):
        merged = stamp(writer_version=3, writer_versions=[1, 2, 3])
        self.assertTrue(is_mixed_history(merged))

    def test_single_writer_is_not_mixed(self):
        self.assertFalse(is_mixed_history(stamp()))

    def test_writer_version_must_appear_in_history(self):
        with self.assertRaises(HonestyError):
            stamp(writer_version=4, writer_versions=[1, 2, 3])

    def test_closed_shape(self):
        malformed = dict(stamp())
        malformed["endpoint"] = "not-admitted"
        with self.assertRaises(HonestyError):
            validate_stamp(malformed)

    def test_all_four_labels_are_admitted(self):
        for label in ("recorded", "archive", "reconstructed", "candle"):
            self.assertEqual(stamp(label=label)["label"], label)


if __name__ == "__main__":
    unittest.main()
