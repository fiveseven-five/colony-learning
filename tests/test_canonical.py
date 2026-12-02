import unittest

from colony_learning.canonical import CanonicalError, canonical_json, digest, is_int


class CanonicalTests(unittest.TestCase):
    def test_key_order_does_not_change_bytes(self):
        left = {"b": 1, "a": [1.5, True, None]}
        right = {"a": [1.5, True, None], "b": 1}
        self.assertEqual(canonical_json(left), canonical_json(right))

    def test_digest_is_domain_separated(self):
        value = {"x": 1}
        self.assertNotEqual(digest("domain-a", value), digest("domain-b", value))
        self.assertEqual(digest("domain-a", value), digest("domain-a", {"x": 1}))

    def test_non_finite_float_is_refused(self):
        with self.assertRaises(CanonicalError):
            canonical_json({"p": float("nan")})
        with self.assertRaises(CanonicalError):
            canonical_json({"p": float("inf")})

    def test_non_string_keys_are_refused(self):
        with self.assertRaises(CanonicalError):
            canonical_json({1: "one"})

    def test_exact_int_only(self):
        self.assertTrue(is_int(3, 0, 5))
        self.assertFalse(is_int(True, 0, 5))
        self.assertFalse(is_int(3.0, 0, 5))


if __name__ == "__main__":
    unittest.main()
