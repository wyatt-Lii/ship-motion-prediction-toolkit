"""Ship motion prediction baseline toolkit."""
from .data import make_windows, load_csv_series, synthetic_wave_motion
from .models import ARModel, LinearWindowModel, SimpleGRU
from .metrics import rmse, mae, correlation, evaluate

__all__ = ["make_windows", "load_csv_series", "synthetic_wave_motion",
           "ARModel", "LinearWindowModel", "SimpleGRU",
           "rmse", "mae", "correlation", "evaluate"]
__version__ = "0.1.0"
