"""Evaluation metrics."""
import numpy as np
import pandas as pd


def bill(sim: pd.DataFrame) -> float:
    return float(sim["cost"].sum())


def savings(sim: pd.DataFrame, baseline: pd.DataFrame) -> float:
    """Fractional bill reduction against a baseline run (e.g. no battery)."""
    return 1.0 - bill(sim) / bill(baseline)


def self_consumption(sim: pd.DataFrame, solar: pd.Series) -> float:
    """Share of solar output used on site (not curtailed or exported)."""
    return 1.0 - float(sim["X"].sum() + sim["E"].sum()) / float(solar.sum())


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))
