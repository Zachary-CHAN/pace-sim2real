"""Seeded, band-limited motor references for both independent simulation engines."""

import numpy as np
from ..excitation import MAX_HZ, bandlimit
from .protocol import SAMPLE_DT

KINDS = ["train_chirp"] + [
    f"{shape}_a{level}"
    for shape in ("multisine", "reverse_chirp", "independent_phases", "smooth_pulses")
    for level in range(3)
]


def _windowed(kind, duration=4.0, dt=SAMPLE_DT):
    t = np.arange(round(duration / dt)) * dt
    w = np.sin(np.pi * np.clip((t - 0.15) / (duration - 0.3), 0, 1)) ** 2
    if kind == "train_chirp":
        q = np.column_stack(
            [
                0.11 * np.sin(2 * np.pi * (0.3 * t + 0.96 * t * t / duration)),
                0.075 * np.sin(2 * np.pi * (0.55 * t + 0.68 * t * t / duration) + 0.8),
            ]
        )
    else:
        shape, level = kind.rsplit("_a", 1)
        level = int(level)
        amplitude = [0.035, 0.075, 0.13][level]
        rng = np.random.default_rng(2026121600 + KINDS.index(kind) * 17)
        phase = rng.uniform(0, 2 * np.pi, size=(2, 3))
        q = np.zeros((len(t), 2))
        for axis in range(2):
            if shape == "multisine":
                frequencies = rng.uniform([0.3, 1.1, 2.3], [0.8, 1.9, 2.7])
                raw = sum(
                    weight * np.sin(2 * np.pi * f * t + p)
                    for weight, f, p in zip([0.6, 0.27, 0.13], frequencies, phase[axis])
                )
            elif shape == "reverse_chirp":
                hi, lo = rng.uniform(2.4, 2.8), rng.uniform(0.25, 0.6)
                raw = np.sin(2 * np.pi * (hi * t + (lo - hi) * t * t / (2 * duration)) + phase[axis, 0])
            elif shape == "independent_phases":
                freq = rng.uniform(0.45, 1.1)
                raw = np.sin(
                    2 * np.pi * freq * t
                    + 0.7 * np.sin(2 * np.pi * 0.65 * t + phase[axis, 1])
                    + phase[axis, 0]
                )
            elif shape == "smooth_pulses":
                raw = 0.5 * (
                    np.tanh(8 * (t - (0.65 + 0.2 * axis)))
                    - 2 * np.tanh(8 * (t - (1.75 + 0.15 * axis)))
                    + np.tanh(8 * (t - (2.8 + 0.1 * axis)))
                )
            else:
                raise ValueError(shape)
            q[:, axis] = amplitude * (1.0 if axis == 0 else 0.7) * raw
    return t, q * w[:, None]


def validate_signal(t, motors, dt):
    """Check sampled motor commands after windowing, including modulation sidebands."""
    if (
        motors.shape != (len(t), 2)
        or not np.isfinite(motors).all()
        or not np.allclose(t, np.arange(len(t)) * dt, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected uniformly sampled finite upper/lower motor references")
    if np.max(np.abs(motors[[0, -1]])) > 1e-12:
        raise ValueError("Motor references must start and finish at zero")
    spectrum = np.abs(np.fft.rfft(motors, axis=0))
    peak = spectrum.max(axis=0)
    above = np.fft.rfftfreq(len(t), d=dt) > MAX_HZ
    if np.any(peak <= 0) or np.any(spectrum[above] > 1e-11 * peak):
        raise ValueError("Motor references must be nonzero and band-limited to 3 Hz")


def signal(kind, duration=4.0, dt=SAMPLE_DT):
    t, raw = _windowed(kind, duration, dt)
    motors = bandlimit(raw, dt) * np.max(np.abs(raw), axis=0)
    validate_signal(t, motors, dt)
    return t, motors
