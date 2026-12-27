"""Baseline predictors: naive, AR, VAR, direct VAR, ARX, ridge, Kalman, GRU."""
import numpy as np


class NaiveModel:
    """Persistence / seasonal-naive baseline: repeat a past value.

    ``period=1`` is persistence (next value = last value); ``period>1``
    is seasonal naive (next value = value one period ago, forecasts
    cycle through the last period). Every fancier model should beat
    this before claiming skill, especially at short horizons where
    persistence is hard to beat on smooth motion. ``period`` is in
    samples (e.g. dominant wave period / dt) and must be chosen from
    training data or physics, not tuned on the test set. On broadband
    seas seasonal naive can be far worse than persistence -- wave
    motion is not strictly periodic (see README).
    """

    def __init__(self, period=1):
        if period < 1 or int(period) != period:
            raise ValueError("period must be a positive integer (samples)")
        self.period = int(period)

    def fit(self, series):
        s = np.asarray(series, dtype=float)
        if s.ndim != 1 or len(s) < self.period:
            raise ValueError("need a 1-D series at least period long")
        if not np.isfinite(s).all():
            raise ValueError("series must be finite")
        return self

    def _cycle(self, history):
        h = np.asarray(history, dtype=float)
        if h.ndim != 1 or len(h) < self.period:
            raise ValueError("history must be 1-D, at least period long")
        if not np.isfinite(h).all():
            raise ValueError("history must be finite")
        return h[-self.period:]

    def predict_one(self, history):
        return float(self._cycle(history)[0])

    def forecast(self, history, steps):
        if steps < 1:
            raise ValueError("steps must be >= 1")
        cycle = self._cycle(history)
        return cycle[np.arange(steps) % self.period]


class ARModel:
    """Autoregressive model of order p, fit by least squares."""
    def __init__(self, order=8):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, series):
        s = np.asarray(series, dtype=float)
        if s.ndim != 1 or len(s) <= self.order:
            raise ValueError("need a 1-D series longer than order")
        X, y = [], []
        for i in range(self.order, len(s)):
            X.append(s[i - self.order:i][::-1]); y.append(s[i])
        X = np.asarray(X); y = np.asarray(y)
        A = np.column_stack([X, np.ones(len(X))])
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.coef_, self.intercept_ = sol[:-1], sol[-1]
        return self

    def predict_one(self, history):
        if self.coef_ is None:
            raise RuntimeError("ARModel is not fitted yet")
        history = np.asarray(history, dtype=float)
        if len(history) < self.order:
            raise ValueError("history shorter than order")
        h = history[-self.order:][::-1]
        return float(h @ self.coef_ + self.intercept_)

    def forecast(self, history, steps):
        hist = list(np.asarray(history, dtype=float))
        out = []
        for _ in range(steps):
            nxt = self.predict_one(hist)
            out.append(nxt); hist.append(nxt)
        return np.asarray(out)


class VARModel:
    """Vector autoregression: joint multi-DOF one-step prediction.

    Fits ``y_t = sum_k A_k y_{t-k}`` by ridge regression on all channels
    at once (e.g. heave/pitch/roll stacked as columns), so cross-channel
    coupling -- pitch leading heave, say -- can help. Channels are
    centred and scaled by their training std first, since heave (m) and
    pitch/roll (deg) live on different scales and ridge would otherwise
    penalise them unevenly. On uncoupled channels expect no gain over
    independent AR models (see ``examples/multi_dof.py``); the joint
    model earns its keep only when the DOFs really are coupled, as in
    measured motion-reference-unit data.
    """

    def __init__(self, order=16, alpha=1e-3):
        if order < 1 or alpha < 0:
            raise ValueError("order must be >= 1 and alpha >= 0")
        self.order, self.alpha = order, alpha
        self.coef_ = None  # (order * n_channels, n_channels), standardised
        self.mean_ = None
        self.scale_ = None

    def fit(self, data):
        Y = np.asarray(data, dtype=float)
        if Y.ndim != 2 or Y.shape[1] < 1 or len(Y) <= self.order:
            raise ValueError("need a 2-D array (n, channels), n > order")
        if not np.isfinite(Y).all():
            raise ValueError("data must be finite")
        self.mean_ = Y.mean(axis=0)
        self.scale_ = Y.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0  # constant channel: centre only
        Z = (Y - self.mean_) / self.scale_
        # Lag-major features: [y_{t-1}, y_{t-2}, ..., y_{t-order}]
        X = np.hstack([Z[self.order - k - 1: len(Z) - k - 1]
                       for k in range(self.order)])
        y = Z[self.order:]
        A = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A, X.T @ y)
        return self

    def predict_one(self, history):
        """Predict the next row after ``history`` (n, channels)."""
        if self.coef_ is None:
            raise RuntimeError("VARModel is not fitted yet")
        H = np.asarray(history, dtype=float)
        if H.ndim != 2 or H.shape[1] != len(self.mean_):
            raise ValueError("history must be (n, channels) as fitted")
        if len(H) < self.order:
            raise ValueError("history shorter than order")
        z = ((H[-self.order:][::-1] - self.mean_) / self.scale_).ravel()
        return (z @ self.coef_) * self.scale_ + self.mean_

    def forecast(self, history, steps):
        """Recursively forecast ``steps`` rows ahead; returns (steps, d)."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        hist = [row for row in np.asarray(history, dtype=float)]
        out = []
        for _ in range(steps):
            nxt = self.predict_one(np.asarray(hist))
            out.append(nxt)
            hist.append(nxt)
        return np.asarray(out)


class DirectVARModel:
    """Direct multi-step VAR: one ridge map per forecast horizon.

    ``VARModel.forecast`` recurses its one-step map, so its own errors
    feed back as inputs and compound. This model instead fits a
    separate ridge regression for each horizon ``h = 1..horizon``
    (history window -> row ``h`` steps ahead, all channels jointly,
    centred/scaled as in ``VARModel``), trading more parameters for
    no error feedback. The maps share one design matrix, so fitting
    costs a single ridge solve with ``horizon * n_channels`` outputs.
    Expect the gain, if any, at longer horizons; at ``h = 1`` it is
    the same model as ``VARModel``.
    """

    def __init__(self, order=16, horizon=10, alpha=1e-3):
        if order < 1 or horizon < 1 or alpha < 0:
            raise ValueError("order/horizon must be >= 1 and alpha >= 0")
        self.order, self.horizon, self.alpha = order, horizon, alpha
        self.coef_ = None  # (order*d, horizon*d), standardised
        self.mean_ = None
        self.scale_ = None

    def fit(self, data):
        Y = np.asarray(data, dtype=float)
        if Y.ndim != 2 or Y.shape[1] < 1 \
                or len(Y) <= self.order + self.horizon - 1:
            raise ValueError("need a 2-D array (n, channels), "
                             "n > order + horizon - 1")
        if not np.isfinite(Y).all():
            raise ValueError("data must be finite")
        self.mean_ = Y.mean(axis=0)
        self.scale_ = Y.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Z = (Y - self.mean_) / self.scale_
        n_rows = len(Z) - self.order - self.horizon + 1
        # Features end at row order-1+i; targets are the next horizon rows.
        X = np.hstack([Z[self.order - k - 1:
                         self.order - k - 1 + n_rows]
                       for k in range(self.order)])
        Yt = np.hstack([Z[self.order + h: self.order + h + n_rows]
                        for h in range(self.horizon)])
        A = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A, X.T @ Yt)
        return self

    def forecast(self, history, steps=None):
        """Forecast rows 1..``steps`` ahead; returns (steps, channels).

        ``steps`` defaults to the fitted horizon and may not exceed it:
        longer leads need a model fitted for them, not extrapolation.
        """
        if self.coef_ is None:
            raise RuntimeError("DirectVARModel is not fitted yet")
        if steps is None:
            steps = self.horizon
        if steps < 1 or steps > self.horizon:
            raise ValueError("steps must be in 1..horizon")
        H = np.asarray(history, dtype=float)
        if H.ndim != 2 or H.shape[1] != len(self.mean_):
            raise ValueError("history must be (n, channels) as fitted")
        if len(H) < self.order:
            raise ValueError("history shorter than order")
        z = ((H[-self.order:][::-1] - self.mean_) / self.scale_).ravel()
        out = (z @ self.coef_).reshape(self.horizon, -1)
        return out[:steps] * self.scale_ + self.mean_


class ARXModel:
    """ARX: autoregression with an exogenous input channel.

    Predicts ``y_t`` from past ``y`` (``order`` lags) plus the
    exogenous series ``u`` at lags ``0..exog_order-1`` -- e.g. wave
    elevation measured upwave (gauge, radar, camera features) driving
    heave, which responds with a lag, so the current wave sample is
    legitimately known at prediction time. That timing assumption is
    the whole model: if ``u_t`` is not actually available when
    predicting ``y_t``, shift ``u`` first or the score is leakage.
    A useless exogenous channel is not free either -- it adds
    parameters and can hurt (see README). ``y`` and each ``u``
    channel are centred/scaled before the ridge solve, as in
    ``VARModel``. ``u`` may be 1-D or (n, channels).
    """

    def __init__(self, order=16, exog_order=16, alpha=1e-3):
        if order < 1 or exog_order < 1 or alpha < 0:
            raise ValueError("orders must be >= 1 and alpha >= 0")
        self.order, self.exog_order, self.alpha = order, exog_order, alpha
        self.coef_ = None
        self.y_mean_ = self.y_scale_ = None
        self.u_mean_ = self.u_scale_ = None

    def _design(self, zy, zu):
        """Rows for targets zy[start:], start = max(order, exog_order-1)."""
        start = max(self.order, self.exog_order - 1)
        cols = [zy[start - k - 1: len(zy) - k - 1].reshape(-1, 1)
                for k in range(self.order)]
        cols += [zu[start - k: len(zu) - k] for k in range(self.exog_order)]
        return np.hstack(cols), zy[start:], start

    def fit(self, series, exog):
        y = np.asarray(series, dtype=float)
        U = np.asarray(exog, dtype=float)
        if U.ndim == 1:
            U = U.reshape(-1, 1)
        if y.ndim != 1 or U.ndim != 2 or len(U) != len(y):
            raise ValueError("need series (n,) and exog (n,) or (n, channels)")
        if len(y) <= max(self.order, self.exog_order - 1):
            raise ValueError("series too short for the given orders")
        if not (np.isfinite(y).all() and np.isfinite(U).all()):
            raise ValueError("data must be finite")
        self.y_mean_, self.y_scale_ = y.mean(), y.std() or 1.0
        self.u_mean_ = U.mean(axis=0)
        self.u_scale_ = U.std(axis=0)
        self.u_scale_[self.u_scale_ == 0] = 1.0
        zy = (y - self.y_mean_) / self.y_scale_
        zu = (U - self.u_mean_) / self.u_scale_
        X, t, _ = self._design(zy, zu)
        A = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A, X.T @ t)
        return self

    def predict_one(self, history, exog_history):
        """Predict y at the time of the last ``exog_history`` row.

        ``history`` holds y strictly before that time; ``exog_history``
        holds u up to and including that time.
        """
        if self.coef_ is None:
            raise RuntimeError("ARXModel is not fitted yet")
        h = np.asarray(history, dtype=float)
        U = np.asarray(exog_history, dtype=float)
        if U.ndim == 1:
            U = U.reshape(-1, 1)
        if h.ndim != 1 or len(h) < self.order:
            raise ValueError("history must be 1-D, at least order long")
        if U.ndim != 2 or U.shape[1] != len(self.u_mean_) \
                or len(U) < self.exog_order:
            raise ValueError("exog_history must be (n, channels) as fitted, "
                             "at least exog_order long")
        zy = (h[-self.order:][::-1] - self.y_mean_) / self.y_scale_
        zu = ((U[-self.exog_order:][::-1] - self.u_mean_)
              / self.u_scale_).ravel()
        return float(np.concatenate([zy, zu]) @ self.coef_
                     * self.y_scale_ + self.y_mean_)

    def forecast(self, history, exog_history, exog_future):
        """Recursive forecast; ``exog_future`` rows are u at each step.

        Unlike a pure AR forecast this needs the exogenous input over
        the forecast window (measured, forecast, or scenario) -- there
        is no honest way around supplying it.
        """
        Uf = np.asarray(exog_future, dtype=float)
        if Uf.ndim == 1:
            Uf = Uf.reshape(-1, 1)
        if Uf.ndim != 2 or len(Uf) < 1:
            raise ValueError("exog_future must be (steps, channels)")
        hist = list(np.asarray(history, dtype=float))
        U = np.asarray(exog_history, dtype=float)
        if U.ndim == 1:
            U = U.reshape(-1, 1)
        out = []
        for row in Uf:
            U = np.vstack([U, row])
            nxt = self.predict_one(hist, U)
            out.append(nxt)
            hist.append(nxt)
        return np.asarray(out)


class LinearWindowModel:
    """Ridge regression from a sliding window to horizon-ahead value."""
    def __init__(self, window=32, horizon=1, alpha=1e-3):
        if window < 1 or horizon < 1 or alpha < 0:
            raise ValueError("window/horizon must be >= 1 and alpha >= 0")
        self.window, self.horizon, self.alpha = window, horizon, alpha
        self.w_ = None; self.b_ = 0.0

    def fit(self, series):
        from .data import make_windows
        X, y = make_windows(series, self.window, self.horizon)
        # Centre both sides: intercept is mean(y) - mean(X) @ w, so a
        # series with a nonzero offset (e.g. draft) is not biased.
        x_mean = X.mean(axis=0)
        Xc, yc = X - x_mean, y - y.mean()
        A = Xc.T @ Xc + self.alpha * np.eye(self.window)
        self.w_ = np.linalg.solve(A, Xc.T @ yc)
        self.b_ = float(y.mean() - x_mean @ self.w_)
        return self

    def predict(self, X):
        if self.w_ is None:
            raise RuntimeError("LinearWindowModel is not fitted yet")
        return np.asarray(X, dtype=float) @ self.w_ + self.b_


class KalmanModel:
    """Constant-velocity Kalman filter baseline (state: position, velocity).

    A classical state-space baseline for oscillatory motion series: the
    filter tracks position/velocity from noisy observations and the
    one-step prediction is the propagated position. ``fit`` estimates the
    process-noise spectral density and measurement-noise variance from the
    second differences of the training series unless they are given.

    >>> model = KalmanModel(dt=0.1).fit([0.0, 0.1, 0.19, 0.27])
    >>> len(model.forecast([0.0, 0.1, 0.19, 0.27], steps=3))
    3
    """

    def __init__(self, dt=0.1, process_noise=None, measurement_noise=None):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.dt = float(dt)
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.q_ = None
        self.r_ = None

    def fit(self, series):
        s = np.asarray(series, dtype=float)
        if len(s) < 3:
            raise ValueError("need at least 3 samples to fit KalmanModel")
        second_diff = np.diff(s, 2)
        if self.process_noise is None:
            accel = second_diff / self.dt ** 2
            self.q_ = float(np.var(accel) * self.dt)
        else:
            self.q_ = float(self.process_noise)
        if self.measurement_noise is None:
            # Var(second difference) = 6 * measurement variance for white noise.
            self.r_ = float(np.var(second_diff) / 6.0)
        else:
            self.r_ = float(self.measurement_noise)
        self.q_ = max(self.q_, 1e-12)
        self.r_ = max(self.r_, 1e-12)
        return self

    def _matrices(self):
        if self.q_ is None or self.r_ is None:
            raise RuntimeError("KalmanModel is not fitted yet")
        dt = self.dt
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q_ * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                                [dt ** 3 / 2.0, dt ** 2]])
        return F, Q

    def _filter(self, series):
        """Run the filter; return (one-step predictions, final state, P)."""
        s = np.asarray(series, dtype=float)
        if len(s) == 0:
            raise ValueError("series must not be empty")
        F, Q = self._matrices()
        x = np.array([s[0], 0.0])
        P = np.eye(2)
        preds = np.empty(len(s))
        for i, z in enumerate(s):
            if i > 0:
                x = F @ x
                P = F @ P @ F.T + Q
            preds[i] = x[0]
            innovation = z - x[0]
            S = P[0, 0] + self.r_
            K = P[:, 0] / S
            x = x + K * innovation
            # Joseph form: keeps P symmetric positive-semidefinite
            # despite floating-point rounding on long series.
            I_KH = np.eye(2); I_KH[:, 0] -= K
            P = I_KH @ P @ I_KH.T + self.r_ * np.outer(K, K)
        return preds, x, P

    def predict_one(self, history):
        """Predict the next value after ``history``."""
        _, x, _ = self._filter(history)
        F, _ = self._matrices()
        return float((F @ x)[0])

    def predict_series(self, series):
        """One-step-ahead predictions for each point (first = first value)."""
        preds, _, _ = self._filter(series)
        return preds

    def forecast(self, history, steps):
        """Propagate the filtered state ``steps`` ahead without updates."""
        _, x, _ = self._filter(history)
        F, _ = self._matrices()
        out = []
        for _ in range(steps):
            x = F @ x
            out.append(x[0])
        return np.asarray(out)


def _sigmoid(x):
    # Clip before exp: identical results in float64, no overflow warning
    # for large-magnitude pre-activations during early training.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


class SimpleGRU:
    """Minimal GRU regressor in pure numpy (manual BPTT, Adam).

    For teaching/baseline use; use PyTorch for production training.
    Input: univariate windows (n, window). Output: scalar per window.
    """
    def __init__(self, hidden=16, seed=0, lr=0.01):
        rng = np.random.default_rng(seed)
        self.h, self.lr = hidden, lr
        s = lambda *shape: rng.normal(0, 0.1, shape)
        self.p = {
            "Wz": s(hidden, 1), "Uz": s(hidden, hidden), "bz": np.zeros(hidden),
            "Wr": s(hidden, 1), "Ur": s(hidden, hidden), "br": np.zeros(hidden),
            "Wh": s(hidden, 1), "Uh": s(hidden, hidden), "bh": np.zeros(hidden),
            "Wo": s(1, hidden), "bo": np.zeros(1),
        }

    def _forward(self, x):
        p, h = self.p, np.zeros(self.h)
        cache = []
        for t in range(len(x)):
            xt = np.array([x[t]])
            z = _sigmoid(p["Wz"] @ xt + p["Uz"] @ h + p["bz"])
            r = _sigmoid(p["Wr"] @ xt + p["Ur"] @ h + p["br"])
            hh = np.tanh(p["Wh"] @ xt + p["Uh"] @ (r * h) + p["bh"])
            h_new = (1 - z) * h + z * hh
            cache.append((xt, h, z, r, hh))
            h = h_new
        return float(np.ravel(p["Wo"] @ h + p["bo"])[0]), h, cache

    def predict(self, X):
        return np.array([self._forward(x)[0] for x in np.asarray(X, dtype=float)])

    def fit(self, X, y, epochs=30):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
        mu, sd = X.mean(), X.std() + 1e-8
        Xn, yn = (X - mu) / sd, (y - mu) / sd
        self.mu_, self.sd_ = mu, sd
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(v) for k, v in self.p.items()}
        step = 0
        for _ in range(epochs):
            for xi, yi in zip(Xn, yn):
                step += 1
                pred, hT, cache = self._forward(xi)
                grads = {k: np.zeros_like(val) for k, val in self.p.items()}
                dpred = 2.0 * (pred - yi)
                grads["Wo"] = dpred * hT.reshape(1, -1)
                grads["bo"] = np.array([dpred])
                dh = dpred * self.p["Wo"][0]
                for xt, h_prev, z, r, hh in reversed(cache):
                    dz = dh * (hh - h_prev) * z * (1 - z)
                    dhh = dh * z * (1 - hh ** 2)
                    dr = (self.p["Uh"].T @ dhh) * h_prev * r * (1 - r)
                    grads["Wz"] += np.outer(dz, xt); grads["Uz"] += np.outer(dz, h_prev); grads["bz"] += dz
                    grads["Wr"] += np.outer(dr, xt); grads["Ur"] += np.outer(dr, h_prev); grads["br"] += dr
                    grads["Wh"] += np.outer(dhh, xt); grads["Uh"] += np.outer(dhh, r * h_prev); grads["bh"] += dhh
                    dh = dh * (1 - z) + self.p["Uz"].T @ dz + self.p["Ur"].T @ dr \
                        + (self.p["Uh"].T @ dhh) * r
                for k in self.p:
                    g = np.clip(grads[k], -5, 5)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g ** 2
                    mh = m[k] / (1 - 0.9 ** step); vh = v[k] / (1 - 0.999 ** step)
                    self.p[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        return self

    def predict_raw(self, X):
        Xn = (np.asarray(X, dtype=float) - self.mu_) / self.sd_
        return self.predict(Xn) * self.sd_ + self.mu_
