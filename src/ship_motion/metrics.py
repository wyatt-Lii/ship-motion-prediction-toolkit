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
