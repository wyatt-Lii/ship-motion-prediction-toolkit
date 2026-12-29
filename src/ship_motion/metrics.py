"""Evaluation metrics."""
import numpy as np


def _pair(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if y.shape != yhat.shape or y.size == 0:
        raise ValueError("y and yhat must be non-empty with equal shape")
    return y, yhat


def rmse(y, yhat):
    y, yhat = _pair(y, yhat)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mae(y, yhat):
    y, yhat = _pair(y, yhat)
    return float(np.mean(np.abs(y - yhat)))


def correlation(y, yhat):
    y, yhat = _pair(y, yhat)
    if y.std() == 0 or yhat.std() == 0:
        return 0.0
    return float(np.corrcoef(y, yhat)[0, 1])


def evaluate(y, yhat):
    return {"rmse": rmse(y, yhat), "mae": mae(y, yhat),
            "corr": correlation(y, yhat)}


def _naive_scale(y_train, period, squared):
    if int(period) != period or period < 1:
        raise ValueError("period must be a positive integer")
    period = int(period)
    train = np.asarray(y_train, float)
    if train.ndim != 1 or train.size <= period or not np.isfinite(train).all():
        raise ValueError("y_train must be finite 1-D, longer than period")
    diffs = train[period:] - train[:-period]
    scale = float(np.mean(diffs ** 2) if squared else np.mean(np.abs(diffs)))
    if scale == 0.0:
        raise ValueError("y_train naive scale is zero (constant at this period)")
    return scale


def mase(y, yhat, y_train, period=1):
    """Mean absolute scaled error (Hyndman & Koehler, 2006).

    MAE divided by the in-sample MAE of the naive forecast on
    ``y_train`` (``period=1`` persistence, ``period>1`` seasonal
    naive, in samples). Scale-free, so heave in metres and pitch in
    degrees become comparable, and values below 1 beat the naive
    forecast *on the training segment* -- not necessarily on the
    test segment: if the sea state roughens after the split, even
    persistence itself can score above 1 out of sample, which is a
    useful shift alarm rather than a contradiction. The scale must
    come from training data only; scaling by test data leaks.
    """
    return mae(y, yhat) / _naive_scale(y_train, period, squared=False)


def rmsse(y, yhat, y_train, period=1):
    """Root mean squared scaled error, the squared-error twin of MASE.

    RMSE divided by the in-sample naive RMSE on ``y_train``; same
    reading as :func:`mase` (below 1 beats in-sample naive), but
    penalises the occasional large miss the way RMSE does, so the
    pair separates "usually better" from "sometimes much worse".
    """
    return rmse(y, yhat) / np.sqrt(_naive_scale(y_train, period, squared=True))


def conformal_interval(y_cal, yhat_cal, yhat, level=0.9):
    """Split-conformal prediction interval from calibration residuals.

    Uses the finite-sample corrected quantile of |y_cal - yhat_cal| as a
    symmetric half-width around ``yhat``. Under exchangeability of the
    calibration and future residuals this gives marginal coverage of at
    least ``level`` without distributional assumptions -- a cheap
    uncertainty baseline to report next to RMSE, since a point forecast
    alone says nothing about how wrong it may be in a shifted sea state.
    Returns ``(lower, upper)`` arrays shaped like ``yhat``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    y_cal, yhat_cal = _pair(y_cal, yhat_cal)
    yhat = np.asarray(yhat, float)
    if yhat.size == 0:
        raise ValueError("yhat must be non-empty")
    residuals = np.abs(y_cal - yhat_cal)
    n = residuals.size
    # conformal quantile index ceil((n + 1) * level), capped at n
    k = min(n, int(np.ceil((n + 1) * level)))
    half_width = np.sort(residuals)[k - 1]
    return yhat - half_width, yhat + half_width


def interval_coverage(y, lower, upper):
    """Fraction of ``y`` inside [lower, upper]; pair with nominal level."""
    y, lower = _pair(y, lower)
    _, upper = _pair(y, upper)
    return float(np.mean((y >= lower) & (y <= upper)))


def motion_sickness_dose(accel, dt):
    """Motion sickness dose value (MSDV, m/s**1.5), ISO 2631-1 Annex D.

    ``MSDV = sqrt(integral of a_w(t)**2 dt)`` where ``a_w`` is the
    frequency-weighted (Wf) vertical acceleration in m/s**2 sampled every
    ``dt`` seconds. Pass already-weighted acceleration for a standards
    value; raw (unweighted) heave acceleration gives only a rough
    screening number, since Wf attenuates away from ~0.17 Hz. Dose grows
    with sqrt(exposure time), so compare equal durations.
    """
    a = np.asarray(accel, float)
    if a.size == 0 or not np.isfinite(a).all():
        raise ValueError("accel must be non-empty and finite")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    return float(np.sqrt(np.sum(a ** 2) * dt))


def vomiting_incidence(msdv, km=1.0 / 3.0):
    """Estimated % of unadapted adults who may vomit, ISO 2631-1 Annex D.

    ``incidence = km * MSDV`` with ``km = 1/3`` for a mixed population of
    unadapted adults; capped at 100%. A population estimate, not a
    per-person prediction.
    """
    if not np.isfinite(msdv) or msdv < 0:
        raise ValueError("msdv must be non-negative")
    if not np.isfinite(km) or km <= 0:
        raise ValueError("km must be positive")
    return float(min(100.0, km * msdv))


def quiescent_windows(channels, thresholds, dt, min_duration):
    """Find calm windows where every channel stays within its threshold.

    ``channels`` and ``thresholds`` are mappings with the same keys, e.g.
    ``{"heave": heave_m, "pitch": pitch_deg}`` with thresholds
    ``{"heave": 0.3, "pitch": 1.0}`` (absolute values, same units as the
    series). A sample is calm when ``abs(value) <= threshold`` for all
    channels. Returns a list of ``(start_s, end_s)`` tuples (end
    exclusive) for maximal calm runs lasting at least ``min_duration``
    seconds -- the windows a landing, transfer or crane operation would
    aim for, and the quantity a motion forecast should be scored on
    when the decision is "go / no-go" rather than RMSE. Run it on a
    forecast to plan, and on measured motion to audit how often such
    windows actually occurred. Thresholds are operation-specific; this
    function deliberately ships no defaults.
    """
    if not channels or set(channels) != set(thresholds):
        raise ValueError("channels and thresholds must have the same keys")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    if not np.isfinite(min_duration) or min_duration <= 0:
        raise ValueError("min_duration must be positive")
    calm = None
    for name, series in channels.items():
        s = np.asarray(series, float)
        limit = thresholds[name]
        if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
            raise ValueError(f"channel {name!r} must be finite 1-D")
        if not np.isfinite(limit) or limit < 0:
            raise ValueError(f"threshold {name!r} must be non-negative")
        if calm is None:
            calm = np.abs(s) <= limit
        elif len(s) != len(calm):
            raise ValueError("all channels must have equal length")
        else:
            calm &= np.abs(s) <= limit
    min_samples = int(np.ceil(min_duration / dt - 1e-9))
    windows, start = [], None
    for i, ok in enumerate(np.append(calm, False)):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= min_samples:
                windows.append((start * dt, i * dt))
            start = None
    return windows


def rolling_origin_backtest(series, make_model, horizon=1,
                            initial_train=None, step=1, refit=True):
    """Rolling-origin (expanding-window) backtest of a univariate model.

    A single train/test split scores one sea-state segment; rolling
    origins score many. For each origin ``t`` (starting at
    ``initial_train``, every ``step`` samples, while a full ``horizon``
    fits), a fresh model from the zero-argument factory ``make_model``
    is fit on ``series[:t]`` only and forecasts ``horizon`` steps from
    that same history -- no future sample ever enters fit or forecast,
    which is the leakage this protocol exists to prevent. With
    ``refit=False`` the model is fit once on the initial window and
    only the forecast history expands (cheaper; scores a frozen model,
    as deployed between retrains).

    ``make_model`` must return an object with ``fit(series)`` and
    ``forecast(history, steps)`` returning ``steps`` values -- the
    shape of ``NaiveModel`` / ``ARModel`` / ``KalmanModel`` here.
    ``initial_train`` defaults to half the series.

    Returns a dict: ``origins`` (first forecast index per origin),
    ``y_true`` / ``y_pred`` of shape ``(n_origins, horizon)``,
    ``rmse_by_horizon`` / ``mae_by_horizon`` /
    ``mean_error_by_horizon`` (signed, prediction minus truth, so a
    drifting bias at long horizons is visible), and overall ``rmse`` /
    ``mae`` pooled over origins and horizons. Overlapping horizons
    (``step < horizon``) share truth samples, so per-horizon scores
    are the honest read; the pooled number double-counts.
    """
    s = np.asarray(series, float)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
        raise ValueError("series must be finite 1-D")
    for name, value in (("horizon", horizon), ("step", step)):
        if int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    horizon, step = int(horizon), int(step)
    if initial_train is None:
        initial_train = len(s) // 2
    if int(initial_train) != initial_train or initial_train < 1:
        raise ValueError("initial_train must be a positive integer")
    initial_train = int(initial_train)
    if initial_train + horizon > len(s):
        raise ValueError("initial_train + horizon exceeds series length")
    if not callable(make_model):
        raise ValueError("make_model must be a zero-argument factory")
    origins = np.arange(initial_train, len(s) - horizon + 1, step)
    y_true = np.stack([s[t:t + horizon] for t in origins])
    y_pred = np.empty_like(y_true)
    model = None
    for i, t in enumerate(origins):
        if refit or model is None:
            model = make_model()
            model.fit(s[:t])
        pred = np.asarray(model.forecast(s[:t], steps=horizon), float)
        if pred.shape != (horizon,) or not np.isfinite(pred).all():
            raise ValueError(
                "model.forecast must return horizon finite values")
        y_pred[i] = pred
    err = y_pred - y_true
    return {
        "origins": origins,
        "y_true": y_true,
        "y_pred": y_pred,
        "rmse_by_horizon": np.sqrt(np.mean(err ** 2, axis=0)),
        "mae_by_horizon": np.mean(np.abs(err), axis=0),
        "mean_error_by_horizon": np.mean(err, axis=0),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
    }
