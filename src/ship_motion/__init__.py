"""Ship motion prediction baseline toolkit."""
from .data import make_windows, load_csv_series, synthetic_wave_motion
from .models import ARModel, LinearWindowModel, KalmanModel, SimpleGRU
from .metrics import (rmse, mae, correlation, evaluate,
                      conformal_interval, interval_coverage)

__all__ = ["make_windows", "load_csv_series", "synthetic_wave_motion",
           "ARModel", "LinearWindowModel", "KalmanModel", "SimpleGRU",
           "rmse", "mae", "correlation", "evaluate",
           "conformal_interval", "interval_coverage"]
__version__ = "0.1.0"
