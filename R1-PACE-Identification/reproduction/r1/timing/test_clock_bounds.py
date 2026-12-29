import unittest

import numpy as np

from .alignment import assess_clock
from .clock_bounds import packet_delay_bounds


class ClockChecks(unittest.TestCase):
    def test_unknown_clock_is_not_calibrated(self):
        t = np.arange(20) * 0.0025
        r = packet_delay_bounds(t + 0.0075, t + 0.03, assess_clock(7.5))
        self.assertFalse(r["absolute_delay_supported"])
        self.assertIsNone(r["delay_median_ms"])
        self.assertAlmostEqual(r["apparent_receive_minus_source_median_ms"], 22.5)

    def test_synthetic_verified_clock_bounds(self):
        t = np.arange(20) * 0.0025
        r = packet_delay_bounds(t + 0.0075, t + 0.03, assess_clock(7.5, True, 0.5))
        np.testing.assert_allclose(r["delay_interval_ms"], [29.5, 30.5])
        self.assertAlmostEqual(r["delay_median_ms"], 30)

    def test_impossible_clock_bounds_rejected(self):
        t = np.arange(20) * 0.0025
        with self.assertRaises(ValueError):
            packet_delay_bounds(t, t + 0.001, assess_clock(0, True, 2))


if __name__ == "__main__":
    unittest.main()
