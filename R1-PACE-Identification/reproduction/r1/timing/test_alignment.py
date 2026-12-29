import unittest

import numpy as np

from .alignment import assess_clock, corrected_estimate, sample_past


class AlignmentTests(unittest.TestCase):
    def test_fractional_linear_signal_and_integer_equivalence(self):
        t = np.arange(30) * 0.0025
        h = np.column_stack((3 * t + 1, -2 * t))
        q = t - 0.003
        v, ok = sample_past(h, q, np.arange(30), 0.0025)
        np.testing.assert_allclose(v[ok], np.column_stack((3 * q + 1, -2 * q))[ok], atol=1e-14)
        a, aa = sample_past(h, t, np.arange(30), 0.0025)
        b, bb = sample_past(h, t, np.arange(30), 0.0025, "nearest")
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(aa, bb)

    def test_reject_future_and_causal_prefix(self):
        h = np.arange(40).reshape(20, 2)
        q = np.arange(20) * 0.0025 - 0.001
        now = np.arange(20)
        before, ok = sample_past(h, q, now, 0.0025)
        changed = h.copy()
        changed[10:] = 10000
        after, _ = sample_past(changed, q, now, 0.0025)
        np.testing.assert_array_equal(before[:10], after[:10])
        v, valid = sample_past(h, np.arange(20) * 0.0025 + 0.001, now, 0.0025)
        self.assertFalse(valid.any())
        np.testing.assert_array_equal(v, 0)

    def test_invalid_timestamp_does_not_pollute_bias(self):
        h = np.ones((10, 2))
        o = h + 0.01
        t = np.arange(10) * 0.0025
        result = corrected_estimate(h, o, t + 1, 0, np.ones(10, bool), 0.0025)
        np.testing.assert_array_equal(result["filtered"], 0)
        self.assertFalse(assess_clock(7.5)["hardware_delay_calibration_supported"])
        with self.assertRaises(ValueError):
            assess_clock(7.5, True)


if __name__ == "__main__":
    unittest.main()
