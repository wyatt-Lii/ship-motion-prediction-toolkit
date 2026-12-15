"""Cross-sea-state generalisation: train once, test in other sea states.

Models are fit on the reference sea state (period/amplitude/noise
scales all 1.0) and evaluated one-step-ahead on heave series from
shifted sea states.  nRMSE is RMSE divided by the test series std, so
conditions with larger motion stay comparable.

    python examples/generalization.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ship_motion import (  # noqa: E402
    ARModel, KalmanModel, evaluate, synthetic_wave_motion)

ORDER = 32
WARMUP = 500


def run():
    train = synthetic_wave_motion(n=3000, dt=0.1, seed=0)["heave"][:2000]
    ar = ARModel(order=ORDER).fit(train)
    kalman = KalmanModel(dt=0.1).fit(train)

    conditions = [
        ("reference", {}),
        ("calmer (amp x0.5)", {"amplitude_scale": 0.5}),
        ("rougher (amp x2)", {"amplitude_scale": 2.0}),
        ("shorter waves (period x0.75)", {"period_scale": 0.75}),
        ("longer waves (period x1.25)", {"period_scale": 1.25}),
        ("noisier sensors (noise x3)", {"noise_scale": 3.0}),
        ("rough + short + noisy", {"amplitude_scale": 2.0,
                                    "period_scale": 0.75,
                                    "noise_scale": 3.0}),
    ]
    rows = []
    for name, scales in conditions:
        series = synthetic_wave_motion(n=3000, dt=0.1, seed=10, **scales)["heave"]
        test = series[WARMUP:]
        ar_preds = [ar.predict_one(series[WARMUP + i - ORDER:WARMUP + i])
                    for i in range(len(test))]
        kalman_preds = kalman.predict_series(series)[WARMUP:]
        std = float(np.std(test))
        rows.append((name, std,
                     evaluate(test, ar_preds)["rmse"],
                     evaluate(test, kalman_preds)["rmse"]))
    return rows


if __name__ == "__main__":
    print("| sea state | heave std (m) | AR(32) RMSE | AR nRMSE |"
          " Kalman RMSE | Kalman nRMSE |")
    print("|---|---|---|---|---|---|")
    for name, std, ar_rmse, kalman_rmse in run():
        print(f"| {name} | {std:.3f} | {ar_rmse:.4f} | {ar_rmse / std:.3f} |"
              f" {kalman_rmse:.4f} | {kalman_rmse / std:.3f} |")
