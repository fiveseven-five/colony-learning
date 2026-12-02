import unittest

from colony_learning.target_spec import (
    TargetSpecError,
    bind_target,
    make_spec,
    prepare_target_spec,
)


class TargetSpecTests(unittest.TestCase):
    def setUp(self):
        self.report = prepare_target_spec(make_spec(instrument="SYNTH", horizon_steps=5))
        self.event = {
            "instrument": "SYNTH",
            "decision_index": 100,
            "horizon_end_index": 105,
            "target_definition": self.report["target_definition"],
        }

    def test_render_names_the_exact_horizon_and_refuses_later_prices(self):
        text = self.report["target_definition"]
        self.assertIn("exact horizon boundary", text)
        self.assertIn("never substitute a later price", text)
        self.assertIn("decision_index + 5 steps", text)

    def test_stream_id_ignores_threshold_but_spec_id_does_not(self):
        other = prepare_target_spec(
            make_spec(instrument="SYNTH", horizon_steps=5, threshold_value=150)
        )
        self.assertNotEqual(self.report["target_spec_id"], other["target_spec_id"])
        self.assertEqual(self.report["stream_id"], other["stream_id"])

    def test_closed_schema_refuses_an_extra_key(self):
        spec = make_spec(instrument="SYNTH", horizon_steps=5)
        spec["note"] = "hello"
        with self.assertRaises(TargetSpecError):
            prepare_target_spec(spec)

    def test_net_role_and_bad_horizon_are_refused(self):
        spec = make_spec(instrument="SYNTH", horizon_steps=5)
        spec["role"] = "net_price_threshold"
        with self.assertRaises(TargetSpecError):
            prepare_target_spec(spec)
        with self.assertRaises(TargetSpecError):
            prepare_target_spec(make_spec(instrument="SYNTH", horizon_steps=0))

    def test_bind_accepts_a_matching_event(self):
        bound = bind_target(spec_report=self.report, event=self.event)
        self.assertEqual(bound["target_spec_id"], self.report["target_spec_id"])
        self.assertFalse(bound["authority"]["promotion_authorized"])

    def test_bind_refuses_instrument_horizon_and_definition_mismatch(self):
        for key, value in (
            ("instrument", "OTHER"),
            ("horizon_end_index", 106),
            ("target_definition", "a different question"),
        ):
            event = dict(self.event)
            event[key] = value
            with self.assertRaises(TargetSpecError):
                bind_target(spec_report=self.report, event=event)


if __name__ == "__main__":
    unittest.main()
