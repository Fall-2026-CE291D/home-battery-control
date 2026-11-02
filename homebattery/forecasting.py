"""Forecasters. Interface: f(series, t, horizon=24) -> next `horizon` values.

To add: random forest (main) and XGBoost (comparison), Steps 1-2.
"""
import numpy as np


def persistence(series: np.ndarray, t: int, horizon: int = 24) -> np.ndarray:
    """Tomorrow = today: forecast series[t : t+horizon] using series[t-24 : t-24+horizon] (same hours yesterday)."""
    idx = np.arange(t, t + horizon) - 24
    idx = np.clip(idx, 0, len(series) - 1)
    return series[idx]


def forecast_matrix(forecaster, series, horizon: int = 24) -> np.ndarray:
    """All forecasts for one year: row t = forecaster(series, t, horizon), shape (hours, horizon). Input for mpc()."""
    series = np.asarray(series, dtype=float)
    return np.stack([forecaster(series, t, horizon) for t in range(len(series))])
