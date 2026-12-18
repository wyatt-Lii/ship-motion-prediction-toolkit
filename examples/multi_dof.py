"""Joint multi-DOF prediction: VAR vs independent AR per channel.

Real heave/pitch/roll are coupled (one wave field drives all three), so
a vector autoregression that sees every channel's history should help --
in principle. The bundled synthetic generator, however, draws each
channel's phases independently, so there is no coupling to exploit and
the joint model has nothing extra to learn. This example reports both
sides honestly: on synthetic data VAR(32) roughly ties independent
AR(32); on coupled data (second half, a synthetic pitch->heave lag) it
wins clearly. Judge joint models on measured MRU data, not on
independent-channel synthetics.

    python examples/multi_dof.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from ship_motion import (ARModel, VARModel, evaluate,  # noqa: E402
                         synthetic_wave_motion)

CHANNELS = ["heave", "pitch", "roll"]
ORDER = 32
N_TRAIN = 3000


def compare(Y, label):
    """One-step RMSE per channel: independent AR vs joint VAR."""
    train, test = Y[:N_TRAIN], Y[N_TRAIN:]
    var = VARModel(order=ORDER).fit(train)
    var_preds = np.array([var.predict_one(Y[N_TRAIN + i - ORDER:N_TRAIN + i])
                          for i in range(len(test))])
    print(label)
    print(f"{'channel':>8} {'AR(32)':>9} {'VAR(32)':>9}  (one-step RMSE)")
    for j, name in enumerate(CHANNELS):
        ar = ARModel(order=ORDER).fit(train[:, j])
        ar_preds = [ar.predict_one(Y[N_TRAIN + i - ORDER:N_TRAIN + i, j])
                    for i in range(len(test))]
        print(f"{name:>8} {evaluate(test[:, j], ar_preds)['rmse']:>9.4f} "
              f"{evaluate(test[:, j], var_preds[:, j])['rmse']:>9.4f}")


def main():
    d = synthetic_wave_motion(n=5000, dt=0.1, seed=0)
    Y = np.column_stack([d[c] for c in CHANNELS])
    compare(Y, "Synthetic benchmark (channels independent by construction):")

    # Coupled variant: heave also responds to pitch 0.5 s earlier, the
    # kind of cross-DOF lag a joint model can exploit and AR cannot see.
    coupled = Y.copy()
    coupled[5:, 0] += 0.3 * Y[:-5, 1]
    compare(coupled, "\nCoupled variant (heave += 0.3 * pitch lagged 0.5 s):")


if __name__ == "__main__":
    main()
