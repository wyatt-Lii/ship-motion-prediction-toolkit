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
