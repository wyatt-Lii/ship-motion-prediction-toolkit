"""Multi-horizon benchmark: how fast does accuracy decay with lead time?

Ship-motion prediction is only useful at a usable lead time (control,
heave compensation, landing windows), so one-step scores flatter every
model. This trains each baseline on the reference sea state and reports
RMSE at 0.1 s to 5 s ahead on held-out data.

    python examples/horizon_benchmark.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from ship_motion import (ARModel, KalmanModel, LinearWindowModel,  # noqa: E402
                         evaluate, make_windows, synthetic_wave_motion)

DT = 0.1
HORIZONS = [1, 5, 10, 20, 50]  # steps -> 0.1, 0.5, 1, 2, 5 seconds


def main():
    heave = synthetic_wave_motion(n=6000, dt=DT, seed=0)["heave"]
    train, test_full = heave[:4000], heave[4000:]
    print(f"{'horizon':>9} {'AR(32)':>9} {'Ridge':>9} {'Kalman':>9}  (RMSE, m)")
    for h in HORIZONS:
        # AR / Kalman: recursive / propagated forecast from each origin
        ar = ARModel(order=32).fit(train)
        kalman = KalmanModel(dt=DT).fit(train)
        origins = range(0, len(test_full) - h, 10)
        y, ar_p, kal_p = [], [], []
        for i in origins:
            hist = heave[:4000 + i]
            y.append(test_full[i + h - 1] if h == 1 else heave[4000 + i + h - 1])
            ar_p.append(ar.forecast(hist[-32:], steps=h)[-1])
            kal_p.append(kalman.forecast(hist[-200:], steps=h)[-1])
        # Ridge: direct model trained for exactly this horizon
        ridge = LinearWindowModel(window=32, horizon=h).fit(train)
        X, y_ridge = make_windows(test_full, 32, h)
        print(f"{h * DT:>8.1f}s {evaluate(y, ar_p)['rmse']:>9.4f} "
              f"{evaluate(y_ridge, ridge.predict(X))['rmse']:>9.4f} "
              f"{evaluate(y, kal_p)['rmse']:>9.4f}")


if __name__ == "__main__":
    main()
