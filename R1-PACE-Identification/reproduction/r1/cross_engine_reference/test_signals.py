"""Exercise every training and holdout input without installing PyBullet."""

import unittest

import numpy as np

from .signals import KINDS, _windowed, signal, validate_signal


class TestFixtureExcitation(unittest.TestCase):
    def test_all_motor_commands_are_band_limited(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                t, x = signal(kind)
                _, raw = _windowed(kind)
                np.testing.assert_allclose(x[[0, -1]], 0, atol=1e-12)
                np.testing.assert_allclose(abs(x).max(axis=0), abs(raw).max(axis=0), atol=1e-12)
                for motor in range(2):
                    self.assertGreater(np.corrcoef(raw[:, motor], x[:, motor])[0, 1], 0.99)
                spectrum = abs(np.fft.rfft(x, axis=0))
                forbidden = np.fft.rfftfreq(len(t), t[1]) > 3.0
                self.assertLess(np.max(spectrum[forbidden] / spectrum.max(axis=0)), 1e-11)

    def test_high_frequency_in_one_motor_is_rejected(self):
        t, x = signal("train_chirp")
        x[:, 1] += 0.005 * np.sin(2 * np.pi * 4.0 * t)
        x[-1, 1] = 0
        with self.assertRaisesRegex(ValueError, "3 Hz"):
            validate_signal(t, x, t[1])
