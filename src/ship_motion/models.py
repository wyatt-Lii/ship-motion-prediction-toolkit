"""Baseline predictors: AR, linear window regression, numpy GRU."""
import numpy as np


class ARModel:
    """Autoregressive model of order p, fit by least squares."""
    def __init__(self, order=8):
        self.order = order
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, series):
        s = np.asarray(series, dtype=float)
        X, y = [], []
        for i in range(self.order, len(s)):
            X.append(s[i - self.order:i][::-1]); y.append(s[i])
        X = np.asarray(X); y = np.asarray(y)
        A = np.column_stack([X, np.ones(len(X))])
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.coef_, self.intercept_ = sol[:-1], sol[-1]
        return self

    def predict_one(self, history):
        h = np.asarray(history, dtype=float)[-self.order:][::-1]
        return float(h @ self.coef_ + self.intercept_)

    def forecast(self, history, steps):
        hist = list(np.asarray(history, dtype=float))
        out = []
        for _ in range(steps):
            nxt = self.predict_one(hist)
            out.append(nxt); hist.append(nxt)
        return np.asarray(out)


class LinearWindowModel:
    """Ridge regression from a sliding window to horizon-ahead value."""
    def __init__(self, window=32, horizon=1, alpha=1e-3):
        self.window, self.horizon, self.alpha = window, horizon, alpha
        self.w_ = None; self.b_ = 0.0

    def fit(self, series):
        from .data import make_windows
        X, y = make_windows(series, self.window, self.horizon)
        A = X.T @ X + self.alpha * np.eye(self.window)
        self.w_ = np.linalg.solve(A, X.T @ (y - y.mean()))
        self.b_ = float(y.mean())
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.w_ + self.b_


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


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
