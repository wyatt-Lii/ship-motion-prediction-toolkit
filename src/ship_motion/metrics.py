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


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _regularized_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    from math import exp, lgamma, log
    front = exp(lgamma(a + b) - lgamma(a) - lgamma(b)
                + a * log(x) + b * log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_two_sided_p(t_stat, df):
    x = df / (df + t_stat ** 2)
    return float(min(1.0, max(0.0, _regularized_beta(x, df / 2.0, 0.5))))


def diebold_mariano(y, yhat1, yhat2, horizon=1, loss="squared"):
    """Diebold-Mariano test of equal predictive accuracy (1995).

    Compares two forecasts of the same ``y`` through the loss
    differential ``d = L(y - yhat1) - L(y - yhat2)``; the null is
    ``mean(d) = 0``. A negative statistic means forecast 1 has the
    lower loss. The long-run variance of ``d`` sums autocovariances
    to lag ``horizon - 1`` (overlapping ``horizon``-step errors are
    serially correlated by construction -- pass the forecast horizon
    in samples, or the test overstates significance), and the
    Harvey-Leybourne-Newbold (1997) small-sample correction scales
    the statistic before a two-sided Student-t p-value with
    ``n - 1`` degrees of freedom. ``loss`` is ``"squared"`` or
    ``"absolute"``.

    A small p-value says the loss gap is unlikely to be split luck;
    it does not say the gap matters operationally, and with nested
    models (one a special case of the other) the standard DM null
    distribution does not apply. Identical forecasts return
    statistic 0 and p-value 1.

    Returns a dict with ``statistic``, ``p_value``,
    ``mean_loss_diff`` (mean of ``d``, in loss units), ``n`` and
    ``horizon``.
    """
    y, yhat1 = _pair(y, yhat1)
    _, yhat2 = _pair(y, yhat2)
    if y.ndim != 1 or not np.isfinite(y).all() \
            or not np.isfinite(yhat1).all() \
            or not np.isfinite(yhat2).all():
        raise ValueError("y, yhat1 and yhat2 must be finite 1-D")
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    n = len(y)
    if horizon >= n:
        raise ValueError("horizon must be smaller than len(y)")
    if loss == "squared":
        d = (y - yhat1) ** 2 - (y - yhat2) ** 2
    elif loss == "absolute":
        d = np.abs(y - yhat1) - np.abs(y - yhat2)
    else:
        raise ValueError('loss must be "squared" or "absolute"')
    mean_d = float(np.mean(d))
    if np.all(d == 0.0):
        return {"statistic": 0.0, "p_value": 1.0,
                "mean_loss_diff": 0.0, "n": n, "horizon": horizon}
    centred = d - mean_d
    long_run_var = float(np.dot(centred, centred) / n)
    for lag in range(1, horizon):
        cov = float(np.dot(centred[lag:], centred[:-lag]) / n)
        long_run_var += 2.0 * cov
    if long_run_var <= 0.0:
        raise ValueError(
            "loss differential has non-positive long-run variance; "
            "the DM statistic is undefined (near-constant differential)")
    stat = mean_d / np.sqrt(long_run_var / n)
    # Harvey-Leybourne-Newbold small-sample correction.
    factor = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    if factor <= 0.0:
        raise ValueError("series too short for this horizon")
    stat = float(stat * np.sqrt(factor))
    return {"statistic": stat,
            "p_value": _t_two_sided_p(stat, n - 1),
            "mean_loss_diff": mean_d, "n": n, "horizon": horizon}


def _gammaincc(a, x):
    """Regularized upper incomplete gamma Q(a, x), no SciPy.

    Series expansion for x < a + 1 (computing P, then 1 - P),
    continued fraction otherwise -- the standard split, since each
    form converges quickly only on its own side.
    """
    from math import exp, lgamma, log
    if x < 0.0 or a <= 0.0:
        raise ValueError("a must be positive and x non-negative")
    if x == 0.0:
        return 1.0
    front = exp(-x + a * log(x) - lgamma(a))
    if x < a + 1.0:
        term, total, n = 1.0 / a, 1.0 / a, 1
        while n < 1000:
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
            n += 1
        return float(min(1.0, max(0.0, 1.0 - front * total)))
    tiny = 1e-300
    b, c, d = x + 1.0 - a, 1.0 / tiny, 0.0
    d = 1.0 / b if b != 0.0 else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return float(min(1.0, max(0.0, front * h)))


def _chi2_sf(stat, df):
    return _gammaincc(df / 2.0, stat / 2.0)


def giacomini_white(y, yhat1, yhat2, horizon=1, loss="squared",
                    instruments=None):
    """Giacomini-White test of conditional predictive ability (2006).

    Diebold-Mariano asks whether two forecasts differ *on average*;
    this asks whether the loss differential ``d = L(y - yhat1) -
    L(y - yhat2)`` is predictable from information available when the
    forecast was made: the null is ``E[h_t * d_t] = 0`` for
    instruments ``h_t``. Rejection means the better model *switches*
    with conditions the instruments capture -- exactly what a sea-state
    shift does to a fixed baseline, and what an unconditional average
    can hide when the two models win in different regimes and tie
    overall.

    ``instruments`` is an ``(n, q)`` array aligned with ``y``; every
    column must be known at forecast time (using contemporaneous
    outcomes leaks and invalidates the test). The default is a
    constant plus the lagged loss differential, which drops the first
    observation. The Wald statistic ``n * g' Omega^-1 g`` with
    ``g = mean(h_t d_t)`` and a Bartlett-weighted long-run covariance
    ``Omega`` (lags to ``horizon - 1``, for overlapping multi-step
    errors) is chi-square with ``q`` degrees of freedom under the
    null; the p-value needs no SciPy. ``loss`` is ``"squared"`` or
    ``"absolute"``. Identical forecasts return statistic 0, p 1.

    Returns a dict with ``statistic``, ``p_value``, ``df``, ``n``
    (observations actually used) and ``horizon``.
    """
    y, yhat1 = _pair(y, yhat1)
    _, yhat2 = _pair(y, yhat2)
    if y.ndim != 1 or not np.isfinite(y).all() \
            or not np.isfinite(yhat1).all() \
            or not np.isfinite(yhat2).all():
        raise ValueError("y, yhat1 and yhat2 must be finite 1-D")
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    if horizon >= len(y):
        raise ValueError("horizon must be smaller than len(y)")
    if loss == "squared":
        d = (y - yhat1) ** 2 - (y - yhat2) ** 2
    elif loss == "absolute":
        d = np.abs(y - yhat1) - np.abs(y - yhat2)
    else:
        raise ValueError('loss must be "squared" or "absolute"')
    if instruments is None:
        h = np.column_stack([np.ones(len(d) - 1), d[:-1]])
        d = d[1:]
    else:
        h = np.asarray(instruments, float)
        if h.ndim == 1:
            h = h.reshape(-1, 1)
        if h.ndim != 2 or h.shape[0] != len(d) or h.shape[1] == 0 \
                or not np.isfinite(h).all():
            raise ValueError(
                "instruments must be finite with shape (len(y), q)")
    n, q = h.shape
    if n <= q:
        raise ValueError("need more observations than instruments")
    if np.all(d == 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "df": q,
                "n": n, "horizon": horizon}
    g = h * d[:, None]
    g_mean = g.mean(axis=0)
    centred = g - g_mean
    omega = centred.T @ centred / n
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon  # Bartlett: keeps Omega PSD
        cov = centred[lag:].T @ centred[:-lag] / n
        omega += weight * (cov + cov.T)
    try:
        solved = np.linalg.solve(omega, g_mean)
    except np.linalg.LinAlgError:
        raise ValueError(
            "instrument/loss covariance is singular; the GW statistic "
            "is undefined (collinear instruments?)") from None
    stat = float(n * g_mean @ solved)
    if not np.isfinite(stat) or stat < 0.0:
        raise ValueError("GW statistic is not finite and non-negative")
    return {"statistic": stat, "p_value": _chi2_sf(stat, q),
            "df": q, "n": n, "horizon": horizon}


def clark_west(y, yhat_small, yhat_large, horizon=1):
    """Clark-West test for nested forecast models (2007).

    When the large model nests the small one (AR(32) vs AR(8), a
    VAR vs its diagonal restriction, a model with vs without wave
    inputs), Diebold-Mariano breaks: under the null the extra
    parameters only add estimation noise, so the raw loss
    differential is biased *against* the large model and its
    variance collapses. Clark & West fix both by testing the
    adjusted differential

        f = e_small^2 - (e_large^2 - (yhat_small - yhat_large)^2)

    whose mean is zero under the null (the small model is true)
    and positive when the large model's extra structure genuinely
    helps. The statistic is the t-ratio of ``mean(f)`` with a
    long-run variance summing autocovariances to lag
    ``horizon - 1`` (overlapping multi-step errors), and the
    p-value is one-sided: small p rejects in favour of the large
    model. Squared loss only -- the adjustment is derived for MSPE.

    Argument order matters: pass the *restricted* (small) forecast
    first. Identical forecasts return statistic 0 and p-value 1
    (no evidence the extra structure helps, by construction).

    Returns a dict with ``statistic``, ``p_value`` (one-sided),
    ``mean_adjusted_diff`` (mean of ``f``, in squared units),
    ``n`` and ``horizon``.
    """
    y, yhat_small = _pair(y, yhat_small)
    _, yhat_large = _pair(y, yhat_large)
    if y.ndim != 1 or not np.isfinite(y).all() \
            or not np.isfinite(yhat_small).all() \
            or not np.isfinite(yhat_large).all():
        raise ValueError(
            "y, yhat_small and yhat_large must be finite 1-D")
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    n = len(y)
    if horizon >= n:
        raise ValueError("horizon must be smaller than len(y)")
    if np.all(yhat_small == yhat_large):
        return {"statistic": 0.0, "p_value": 1.0,
                "mean_adjusted_diff": 0.0, "n": n, "horizon": horizon}
    f = ((y - yhat_small) ** 2
         - ((y - yhat_large) ** 2 - (yhat_small - yhat_large) ** 2))
    mean_f = float(np.mean(f))
    centred = f - mean_f
    long_run_var = float(np.dot(centred, centred) / n)
    for lag in range(1, horizon):
        cov = float(np.dot(centred[lag:], centred[:-lag]) / n)
        long_run_var += 2.0 * cov
    if long_run_var <= 0.0:
        raise ValueError(
            "adjusted differential has non-positive long-run "
            "variance; the Clark-West statistic is undefined "
            "(near-constant differential)")
    stat = float(mean_f / np.sqrt(long_run_var / n))
    # One-sided: only a positive statistic favours the large model.
    two_sided = _t_two_sided_p(stat, n - 1)
    p_value = 0.5 * two_sided if stat > 0 else 1.0 - 0.5 * two_sided
    return {"statistic": stat, "p_value": float(p_value),
            "mean_adjusted_diff": mean_f, "n": n, "horizon": horizon}


def _forecast_stack(forecasts):
    stack = np.asarray(forecasts, float)
    if stack.ndim != 2 or stack.shape[0] == 0 or stack.shape[1] == 0 \
            or not np.isfinite(stack).all():
        raise ValueError(
            "forecasts must be finite with shape (n_models, n)")
    return stack


def inverse_mse_weights(y_val, forecasts_val):
    """Combination weights proportional to 1 / validation MSE.

    ``forecasts_val`` has shape ``(n_models, n)`` aligned with
    ``y_val``. The validation segment must precede (and not overlap)
    the segment the combination is scored on: weights estimated on
    the test segment leak and flatter the combination. A model with
    exactly zero validation MSE takes all the weight (split equally
    if several do), rather than dividing by zero.
    """
    y_val = np.asarray(y_val, float)
    stack = _forecast_stack(forecasts_val)
    if y_val.ndim != 1 or len(y_val) != stack.shape[1] \
            or not np.isfinite(y_val).all():
        raise ValueError("y_val must be finite 1-D matching forecasts")
    mse = np.mean((stack - y_val) ** 2, axis=1)
    perfect = mse == 0.0
    if perfect.any():
        return perfect / perfect.sum()
    inv = 1.0 / mse
    return inv / inv.sum()


def combine_forecasts(forecasts, weights=None):
    """Combine model forecasts by (weighted) averaging.

    ``forecasts`` has shape ``(n_models, n)``; ``weights=None`` is
    the simple average, otherwise weights are normalised to sum to
    one and must be non-negative. Averaging is the oldest forecast
    combination baseline (Bates & Granger, 1969) and is hard to
    beat when model errors are imperfectly correlated -- but it
    cannot beat the best member by much when one model dominates
    and errors are highly correlated, as AR and Kalman errors on
    the same series usually are. Estimate non-uniform weights on a
    validation segment only (see :func:`inverse_mse_weights`), and
    score the combination on data neither model nor weights saw.
    """
    stack = _forecast_stack(forecasts)
    if weights is None:
        return stack.mean(axis=0)
    w = np.asarray(weights, float)
    if w.ndim != 1 or len(w) != stack.shape[0] \
            or not np.isfinite(w).all() or (w < 0).any() \
            or w.sum() <= 0:
        raise ValueError(
            "weights must be non-negative, one per model, sum > 0")
    return (w / w.sum()) @ stack
