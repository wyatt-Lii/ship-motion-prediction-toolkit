"""Data loading, sliding windows and synthetic wave-driven motion."""
import csv
import math
from datetime import datetime, timezone

import numpy as np


def load_csv_series(path, column=0, skip_header=True):
    """Load a 1-D float series from a CSV column.

    ``column`` may be an integer index or a header name (e.g. ``"heave"``),
    which is how real motion-sensor exports usually arrive. Blank lines
    are skipped; a non-numeric cell raises ``ValueError`` with its line
    number instead of silently corrupting the series.
    """
    vals = []
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError("CSV file is empty")
    if isinstance(column, str):
        header = [c.strip() for c in rows[0]]
        if column not in header:
            raise ValueError(f"column {column!r} not in header {header}")
        column, rows = header.index(column), rows[1:]
    elif skip_header:
        try:
            float(rows[0][column])
        except (ValueError, IndexError):
            rows = rows[1:]
    for i, r in enumerate(rows, start=1):
        try:
            vals.append(float(r[column]))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"bad numeric value at data row {i}: {r!r}") from exc
    if not vals:
        raise ValueError("no numeric data rows found")
    return np.asarray(vals, dtype=float)


def load_csv_channels(path, columns=None):
    """Load several named channels from a headed CSV (e.g. an MRU log).

    Returns a dict mapping column name to 1-D float array, in the
    requested order -- ready to stack for ``VARModel`` or pass to
    ``quiescent_windows``.  ``columns=None`` loads every header column.
    Blank lines are skipped; a missing/duplicate column or a
    non-numeric cell raises ``ValueError`` naming the column/row.
    If a ``time`` column is loaded it must be strictly increasing,
    which catches shuffled or duplicated log segments early.
    """
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError("CSV file is empty")
    header = [c.strip() for c in rows[0]]
    if len(set(header)) != len(header):
        raise ValueError(f"duplicate column names in header {header}")
    names = list(header) if columns is None else list(columns)
    if not names:
        raise ValueError("columns must not be empty")
    missing = [c for c in names if c not in header]
    if missing:
        raise ValueError(f"columns {missing} not in header {header}")
    idx = [header.index(c) for c in names]
    cols = {c: [] for c in names}
    for i, r in enumerate(rows[1:], start=1):
        for c, j in zip(names, idx):
            try:
                cols[c].append(float(r[j]))
            except (ValueError, IndexError) as exc:
                raise ValueError(
                    f"bad numeric value in column {c!r} at data row {i}: {r!r}"
                ) from exc
    if not rows[1:]:
        raise ValueError("no numeric data rows found")
    out = {c: np.asarray(v, dtype=float) for c, v in cols.items()}
    if "time" in out and len(out["time"]) > 1 and np.any(np.diff(out["time"]) <= 0):
        raise ValueError("time column is not strictly increasing")
    return out


_AIS_ALIASES = {
    "time": ("timestamp", "time", "datetime", "date_time"),
    "lat": ("lat", "latitude"),
    "lon": ("lon", "lng", "longitude"),
    "sog": ("sog", "speed_over_ground"),
    "cog": ("cog", "course_over_ground"),
    "heading": ("heading", "hdg"),
    "mmsi": ("mmsi",),
}


def _ais_time(value, row):
    text = value.strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"bad timestamp at data row {row}: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _ais_mmsi(value):
    """Normalise an MMSI for matching: spreadsheet exports often render
    it as ``111111111.0`` or strip/keep leading zeros inconsistently."""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def load_ais_track(path, mmsi=None):
    """Load one vessel's AIS track from a headed CSV export.

    Column names are matched case-insensitively through common aliases
    (``timestamp``/``time``, ``lat``/``latitude``, ``lon``/``longitude``,
    optional ``sog``/``cog``/``heading``/``mmsi``). Timestamps may be
    epoch seconds or ISO 8601 (naive values are read as UTC, as AIS is
    UTC). Rows are sorted by time and duplicate timestamps dropped
    (first kept), because AIS feeds arrive irregularly and out of
    order. If the file holds several vessels, pass ``mmsi`` to select
    one -- mixing tracks silently would corrupt any forecast target.

    Returns a dict with ``time`` (seconds since the first fix),
    ``lat``/``lon`` (degrees) and whichever of ``sog`` (knots),
    ``cog``/``heading`` (degrees) were present. The AIS "not
    available" sentinels ``cog=360`` and ``heading=511`` become NaN
    rather than raising. Note the sampling is
    irregular: resample with ``resample_irregular`` before feeding
    fixed-step models such as ``VARModel``.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("AIS CSV needs a header and at least one data row")
    header = [c.strip().lower() for c in rows[0]]
    col = {}
    for name, aliases in _AIS_ALIASES.items():
        col[name] = next((header.index(a) for a in aliases if a in header), None)
    missing = [n for n in ("time", "lat", "lon") if col[n] is None]
    if missing:
        raise ValueError(f"AIS columns {missing} not in header {header}")
    records = []
    vessels = set()
    wanted = _ais_mmsi(mmsi) if mmsi is not None else None
    for i, r in enumerate(rows[1:], start=1):
        vessel = None
        if col["mmsi"] is not None:
            try:
                vessel = _ais_mmsi(r[col["mmsi"]])
            except IndexError:
                vessel = None
            if vessel:
                vessels.add(vessel)
        # Skip other vessels before parsing, so their bad rows cannot
        # block loading the track that was asked for.
        if wanted is not None and vessel != wanted:
            continue
        try:
            rec = {"time": _ais_time(r[col["time"]], i),
                   "lat": float(r[col["lat"]]), "lon": float(r[col["lon"]])}
            for name in ("sog", "cog", "heading"):
                if col[name] is not None:
                    rec[name] = float(r[col[name]])
        except (ValueError, IndexError) as exc:
            if isinstance(exc, ValueError) and "timestamp" in str(exc):
                raise
            raise ValueError(f"bad AIS value at data row {i}: {r!r}") from exc
        if not all(math.isfinite(rec[n]) for n in ("time", "lat", "lon")):
            raise ValueError(f"non-finite AIS value at data row {i}: {r!r}")
        if not -90.0 <= rec["lat"] <= 90.0 or not -180.0 <= rec["lon"] <= 180.0:
            raise ValueError(f"lat/lon out of range at data row {i}: {r!r}")
        if "sog" in rec and not (math.isfinite(rec["sog"]) and rec["sog"] >= 0):
            raise ValueError(f"sog out of range at data row {i}: {r!r}")
        for name, sentinel in (("cog", 360.0), ("heading", 511.0)):
            if name in rec:
                if rec[name] == sentinel:
                    rec[name] = float("nan")  # AIS "not available"
                elif not 0.0 <= rec[name] < 360.0:
                    raise ValueError(f"{name} out of range at data row {i}: {r!r}")
        records.append(rec)
    if mmsi is None and len(vessels) > 1:
        raise ValueError(
            f"AIS file holds {len(vessels)} vessels {sorted(vessels)}; "
            "pass mmsi= to select one track")
    if not records:
        raise ValueError(f"no AIS rows for mmsi={mmsi!r}")
    records.sort(key=lambda rec: rec["time"])
    deduped = [records[0]]
    for rec in records[1:]:
        if rec["time"] > deduped[-1]["time"]:
            deduped.append(rec)
    out = {name: np.asarray([rec[name] for rec in deduped], dtype=float)
           for name in deduped[0]}
    out["time"] = out["time"] - out["time"][0]
    return out


def resample_irregular(time, values, dt, max_gap=None):
    """Resample irregularly sampled data onto a fixed-step grid.

    AIS fixes and dropped MRU frames arrive at uneven intervals, but
    the forecasting baselines here assume a fixed step.  This linearly
    interpolates ``values`` (1-D, or 2-D ``(n, channels)``) onto
    ``time[0], time[0] + dt, ...`` up to the last sample, returning
    ``(grid_time, resampled)`` with the same dimensionality as the
    input.

    Interpolation across a long silence invents motion that was never
    observed, so pass ``max_gap`` (seconds): grid points whose
    bracketing samples are farther apart than that become NaN instead
    of a straight line across the gap (points landing exactly on a
    sample are kept).  ``max_gap=None`` interpolates across any gap.
    NaN samples (e.g. AIS ``cog``/``heading`` sentinels from
    ``load_ais_track``) poison the grid points next to them rather
    than being silently filled.  Angular channels that wrap through
    360/0 must be unwrapped (``np.unwrap``) first -- linear
    interpolation would otherwise swing through 180 degrees.
    """
    t = np.asarray(time, dtype=float)
    v = np.asarray(values, dtype=float)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("time must be 1-D with at least 2 samples")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("time must be finite and strictly increasing")
    if v.ndim not in (1, 2) or len(v) != len(t):
        raise ValueError("values must be 1-D or (n, channels) matching time")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be > 0")
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap <= 0):
        raise ValueError("max_gap must be > 0 or None")
    n_grid = int(np.floor((t[-1] - t[0]) / dt + 1e-9)) + 1
    grid = t[0] + dt * np.arange(n_grid)
    cols = v[:, None] if v.ndim == 1 else v
    out = np.column_stack([np.interp(grid, t, cols[:, j])
                           for j in range(cols.shape[1])])
    if max_gap is not None:
        idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        gap = t[idx] - t[idx - 1]
        exact = (grid == t[idx - 1]) | (grid == t[idx])
        out[(gap > max_gap) & ~exact] = np.nan
    return grid, (out[:, 0] if v.ndim == 1 else out)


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
