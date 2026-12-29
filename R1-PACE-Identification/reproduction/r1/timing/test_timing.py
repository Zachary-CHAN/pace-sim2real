import unittest

import numpy as np

from .timing import fit_clock_interval, stage_delay_intervals


class TimingTests(unittest.TestCase):
    def exchanges(self, forward=0.001, reverse=0.005, offset=0.0075):
        t = np.arange(20) * 0.02
        return np.column_stack(
            (t, t + forward + offset, t + forward + 0.0002 + offset, t + forward + 0.0002 + reverse)
        )

    def test_asymmetry_interval_not_midpoint_certainty(self):
        r = fit_clock_interval(self.exchanges(), 1)
        self.assertTrue(r["valid"])
        self.assertLess(r["offset_interval_ms"][0], 7.5)
        self.assertGreater(r["offset_interval_ms"][1], 7.5)
        self.assertAlmostEqual(r["offset_midpoint_ms"], 5.5)
        self.assertFalse(r["precise_enough"])

    def test_stage_separation(self):
        c = fit_clock_interval(self.exchanges(0.0001, 0.0001), 1)
        r = stage_delay_intervals([[1, 1.0275, 1.035, 1.05, 1.0725]], c)
        self.assertTrue(r["valid"])
        for name, truth in [
            ("command_transport", 20),
            ("robot_queue", 7.5),
            ("send_to_apply", 27.5),
            ("feedback_transport", 30),
        ]:
            lo, hi = r["intervals_ms"][name][0]
            self.assertLessEqual(lo, truth + 1e-9)
            self.assertGreaterEqual(hi, truth - 1e-9)

    def test_jump_future_and_bad_order_rejected(self):
        x = self.exchanges(0.0001, 0.0001)
        x[10:, 1:3] += 0.005
        self.assertFalse(fit_clock_interval(x, 1)["valid"])
        with self.assertRaises(ValueError):
            fit_clock_interval(self.exchanges(), 0.1)
        x = self.exchanges()
        x[:, 2] = x[:, 1] - 0.01
        with self.assertRaises(ValueError):
            fit_clock_interval(x, 1)

    def test_random_nonnegative_delay_coverage(self):
        rng = np.random.default_rng(12400001)
        for _ in range(100):
            t = np.arange(30) * 0.02
            theta = rng.uniform(-0.1, 0.1)
            f = rng.uniform(0.0001, 0.02, 30)
            b = rng.uniform(0.0001, 0.02, 30)
            p = rng.uniform(0, 0.001, 30)
            x = np.column_stack((t, t + f + theta, t + f + p + theta, t + f + p + b))
            r = fit_clock_interval(x, 1)
            self.assertTrue(r["valid"])
            lo, hi = r["offset_interval_ms"]
            self.assertLessEqual(lo, theta * 1000 + 1e-8)
            self.assertGreaterEqual(hi, theta * 1000 - 1e-8)

    def test_declared_drift_and_resolution_cover_reference(self):
        x = self.exchanges(0.0002, 0.0002)
        rho = 0.0002
        x[:, 1] += rho * (x[:, 0] + 0.0002)
        x[:, 2] += rho * (x[:, 0] + 0.0004)
        x = np.round(x / 0.0001) * 0.0001
        r = fit_clock_interval(x, 8, drift_ppm=200, stamp_error_ms=0.05)
        lo, hi = r["offset_interval_ms"]
        self.assertLessEqual(lo, 9.1)
        self.assertGreaterEqual(hi, 9.1)


if __name__ == "__main__":
    unittest.main()
