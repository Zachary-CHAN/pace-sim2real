"""Band-limited position commands at the controller clock (before sample-and-hold)."""

import numpy as np

MAX_HZ = 3.0


def bandlimit(values, dt, *, cutoff=MAX_HZ, normalize=True):
    """Project onto Fourier bins up to cutoff, with both sampled endpoints zero.

    The two endpoint constraints are solved inside the retained frequency space.
    Normalized waveforms have zero mean and unit peak per column. For motor
    offsets preserve scale and allow the small DC shift from nonlinear IK.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim not in (1, 2) or not np.isfinite(x).all() or not 0 < dt < 0.5 / MAX_HZ:
        raise ValueError("Expected uniformly sampled finite commands")
    n = len(x)
    if not 0 < cutoff <= MAX_HZ or n * dt * cutoff < 2 - 1e-10:
        raise ValueError("Need at least two Fourier bins at or below the 3 Hz ceiling")
    bins = np.arange(1, int(np.floor(n * dt * cutoff + 1e-10)) + 1)
    coeff = np.fft.rfft(x.reshape(n, -1), axis=0)
    coeff[bins[-1] + 1 :] = 0
    if normalize:
        coeff[0] = 0
    # Evaluate the real Fourier series at samples 0 and n-1.
    angle = 2 * np.pi * bins / n
    ends = np.vstack(
        (np.r_[np.ones_like(angle), np.zeros_like(angle)], np.r_[np.cos(angle), np.sin(angle)])
    )
    z = np.vstack((coeff[bins].real, coeff[bins].imag))
    error = ends @ z + coeff[0].real / 2
    z -= ends.T @ np.linalg.solve(ends @ ends.T, error)
    coeff[bins] = z[: len(bins)] + 1j * z[len(bins) :]
    y = np.fft.irfft(coeff, n=n, axis=0)
    y[[0, -1]] = 0.0  # remove floating-point roundoff only
    if normalize:
        peak = np.max(np.abs(y), axis=0)
        if np.any(peak < 1e-12):
            raise ValueError("No excitation in the requested band")
        y /= peak
    return y.reshape(x.shape)


def waveform(t, duration, f0, f1, *, channel=0):
    """Smooth swept sine. Different channels use distinct phases and sweep laws."""
    if not (0 < f0 <= MAX_HZ and 0 < f1 <= MAX_HZ):
        raise ValueError("Excitation frequencies must be positive and at most 3 Hz")
    t = np.asarray(t, dtype=float)
    dt = t[1] - t[0]
    if abs(len(t) * dt - duration) > dt / 2 + 1e-10 or not np.allclose(t, np.arange(len(t)) * dt):
        raise ValueError("Inconsistent excitation clock")
    u = t / duration
    # Monotone sweep with instantaneous frequency f0 + (f1-f0) * u**power.
    power = (1.0, 0.5, 1.8, 3.0, 0.75, 1.4)[channel % 6]
    phase = 2 * np.pi * t * (f0 + (f1 - f0) * u**power / (power + 1))
    signal = np.sin(phase + 0.75 * np.pi * channel) * np.sin(np.pi * u) ** 2
    return bandlimit(signal, dt, cutoff=max(f0, f1))


def motor_commands(ankle, positions, dt):
    """Filter IK harmonics before sending either motor, keeping the initial pose."""
    motor = ankle.inverse(positions)
    return motor[0] + bandlimit(motor - motor[0], dt, normalize=False)
