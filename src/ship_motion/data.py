"""Data loading, sliding windows and synthetic wave-driven motion."""
import csv
import numpy as np


def load_csv_series(path, column=0, skip_header=True):
    """Load a 1-D float series from a CSV column."""
    vals = []
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if skip_header and rows:
        try:
            float(rows[0][column])
        except (ValueError, IndexError):
            rows = rows[1:]
    for r in rows:
        if r:
            vals.append(float(r[column]))
    return np.asarray(vals, dtype=float)


def make_windows(series, window=32, horizon=1):
    """Sliding-window supervised dataset.

    Returns X (n, window), y (n,) predicting `horizon` steps ahead
    from the end of each window.
    """
    s = np.asarray(series, dtype=float)
    if s.ndim != 1:
        raise ValueError("series must be 1-D")
    if window < 1 or horizon < 1:
        raise ValueError("window and horizon must be >= 1")
    n = len(s) - window - horizon + 1
    if n <= 0:
        raise ValueError("series too short for window+horizon")
    # Strided view + copy: ~7x faster than stacking slices on long series,
    # and the copy keeps X writable/independent of the input.
    X = np.lib.stride_tricks.sliding_window_view(s, window)[:n].copy()
    y = s[window + horizon - 1: window + horizon - 1 + n]
    return X, y


def synthetic_wave_motion(n=2000, dt=0.1, seed=0, period_scale=1.0,
                          amplitude_scale=1.0, noise_scale=1.0):
    """Synthetic heave/pitch-like motion: sum of wave components + noise.

    Returns dict with time, heave (m), pitch (deg), roll (deg).
    Components mimic a JONSWAP-like spread around a peak period.

    The scale factors describe a sea state relative to the reference
    condition (all 1.0, which reproduces the original benchmark):
    ``period_scale`` stretches wave periods, ``amplitude_scale`` scales
    motion amplitude and ``noise_scale`` scales sensor noise.  Use them
    to test how a model trained in one sea state generalises to others
    (see ``examples/generalization.py``).
    """
    if period_scale <= 0 or amplitude_scale <= 0 or noise_scale < 0:
        raise ValueError("period/amplitude scales must be > 0, noise >= 0")
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    def channel(peak_period, amp, phase0):
        peak_period = peak_period * period_scale
        out = np.zeros(n)
        for k in range(12):
            period = peak_period * (0.6 + 0.8 * k / 11)
            a = amp * amplitude_scale * np.exp(
                -0.5 * ((period - peak_period) / (0.35 * peak_period)) ** 2)
            out += a * np.sin(2 * np.pi * t / period + phase0 + rng.uniform(0, 6.28))
        return out
    heave = channel(8.0, 0.35, 0.0) + rng.normal(0, 0.01 * noise_scale, n)
    pitch = channel(9.0, 1.2, 1.0) + rng.normal(0, 0.03 * noise_scale, n)
    roll = channel(12.0, 2.0, 2.0) + rng.normal(0, 0.05 * noise_scale, n)
    return {"time": t, "heave": heave, "pitch": pitch, "roll": roll}
