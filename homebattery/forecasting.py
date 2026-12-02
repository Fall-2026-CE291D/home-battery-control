"""Forecasters. Interface: f(series, t, horizon=24) -> next `horizon` values.
For mpc(), all forecasts of a year go in one matrix (hours x horizon): forecast_matrix() or ml_forecast_matrix().
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


def persistence(series: np.ndarray, t: int, horizon: int = 24) -> np.ndarray:
    """Tomorrow = today: forecast series[t : t+horizon] using series[t-24 : t-24+horizon] (same hours yesterday)."""
    idx = np.arange(t, t + horizon) - 24
    idx = np.clip(idx, 0, len(series) - 1)
    return series[idx]


def forecast_matrix(forecaster, series, horizon: int = 24) -> np.ndarray:
    """All forecasts for one year: row t = forecaster(series, t, horizon), shape (hours, horizon). Input for mpc()."""
    series = np.asarray(series, dtype=float)
    return np.stack([forecaster(series, t, horizon) for t in range(len(series))])


# ---- Machine-learning load forecasts (Step 1) ----
# One model for all 24 leads: a row = (forecast made at hour t, target hour j = t + lead). Every feature is known at
# hour t: target-hour calendar, the lead, the latest load L(t-1), the mean of the last 24 h, the load at the same
# hour one day and one week before the target, and the mean of that hour over the last 7 days (j-24 <= t-1 for
# leads 0-23, so all of these are already observed).
FEATURES = ["lead", "hour", "weekday", "month", "holiday", "lag_1h", "mean_24h", "lag_24h", "lag_168h", "same_hour_7d"]


def _features(load: pd.Series, horizon: int = 24) -> pd.DataFrame:
    """Feature rows for every (origin t, lead k); targets past the end repeat the last hour (as mpc() does)."""
    y = load.to_numpy(dtype=float)
    T = len(y)
    t = np.repeat(np.arange(T), horizon)
    k = np.tile(np.arange(horizon), T)
    j = np.minimum(t + k, T - 1)
    at = lambda idx: y[np.clip(idx, 0, T - 1)]
    mean_24h = pd.Series(y).shift(1).rolling(24, min_periods=1).mean().bfill().to_numpy()
    when = load.index[j]
    holidays = USFederalHolidayCalendar().holidays(when.min(), when.max())
    return pd.DataFrame({
        "origin": t, "lead": k, "hour": when.hour, "weekday": when.dayofweek, "month": when.month,
        "holiday": when.normalize().isin(holidays).astype(int),
        "lag_1h": at(t - 1), "mean_24h": mean_24h[t], "lag_24h": at(j - 24), "lag_168h": at(j - 168),
        "same_hour_7d": np.mean([at(j - 24 * day) for day in range(1, 8)], axis=0),
        "target": y[j],
    })


def make_model(kind: str = "rf"):
    """'rf' = random forest (main), 'xgb' = XGBoost (comparison)."""
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5, n_jobs=-1,
                                     random_state=0)
    if kind == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, n_jobs=-1, random_state=0)
    raise ValueError(kind)


def ml_forecast_matrix(load: pd.Series, kind: str = "rf", horizon: int = 24, n_blocks: int = 6) -> np.ndarray:
    """Out-of-sample forecasts for the whole year, shape (hours, horizon), for mpc().

    The year is cut into n_blocks blocks of consecutive months (6 = two months each). Forecasts made in a block
    come from a model trained on the other blocks, so no forecast is scored on data its model was trained on.
    (Training on later months is not possible in real time, but lets us simulate a full year.)
    """
    F = _features(load, horizon)
    usable = F["origin"] >= 168                             # one week of history needed for the lags
    block = (pd.Series(load.index.month[F["origin"]]) - 1) * n_blocks // 12
    out = np.empty(len(F))
    for b in range(n_blocks):
        train, pred = usable & (block != b), block == b
        model = make_model(kind).fit(F.loc[train, FEATURES], F.loc[train, "target"])
        out[pred.to_numpy()] = model.predict(F.loc[pred, FEATURES])
    return np.clip(out, 0, None).reshape(len(load), horizon)


def _solar_features(actual: pd.Series, fc1_pv: pd.Series, fc1_cloud: pd.Series, horizon=24):
    act, pv, cloud = actual.to_numpy(dtype=float), fc1_pv.to_numpy(dtype=float), fc1_cloud.to_numpy(dtype=float)
    T = len(act)
    t = np.repeat(np.arange(T), horizon)
    k = np.tile(np.arange(horizon), T)
    j = np.minimum(t + k, T - 1)
    at = lambda arr, idx: arr[np.clip(idx, 0, T - 1)]

    return pd.DataFrame({
        "origin": t, "lead": k, "hour": actual.index[j].hour, "month": actual.index[j].month, 
        "fc1_pv": at(pv, j ), #forecasted solar at target hour
        "fc1_cloud": at(cloud, j), #forecasted cloud cover at target hour
        "yesterday": at(act, j - 24), #actual solar at same hour yesterday
        "mean_3d": np.mean([at(act, j - 24), at(act, j - 48), at(act, j - 72)], axis=0), #mean actual solar at same hour over last 3 days
        "target": at(act, j), #actual solar at target hour
    })

SOLAR_FEATURES = ["lead", "month", "hour", "fc1_pv", "fc1_cloud", "yesterday", "mean_3d"]

def solar_forecast_matrix(actual, fc1_pv, fc1_cloud, kind="rf", horizon=24, n_blocks=6):
    """Out-of-sample solar forecasts (per kW of panels) for the whole year, shape (hours, horizon), for mpc()."""
    F = _solar_features(actual, fc1_pv, fc1_cloud, horizon)
    usable = F["origin"] >=72   #3 days of history needed for the mean_3d feature
    block = (pd.Series(actual.index.month[F["origin"]]) - 1) * n_blocks // 12
    out = np.empty(len(F))
    for b in range(n_blocks):
        train, pred = usable & (block !=b), block == b
        model = make_model(kind).fit(F.loc[train, SOLAR_FEATURES], F.loc[train, "target"])
        out[pred.to_numpy()] = model.predict(F.loc[pred, SOLAR_FEATURES])
    return np.clip(out, 0, None).reshape(len(actual), horizon)


# ---- Pooled forecasts for an unseen home ----
# One model trained on the other homes only, so it works for a newly installed home with no training history.
# Homes differ in size, so every load feature and target is divided by that home's Jan-Aug mean load (its scale)
# and the forecast is multiplied back. Compared with per-home models in scripts/forecast_global_vs_local.py.
LOAD_FEATURES = ["lag_1h", "mean_24h", "lag_24h", "lag_168h", "same_hour_7d"]


def _scaled_features(load: pd.Series, horizon: int = 24):
    scale = load[load.index.month <= 8].mean()
    F = _features(load, horizon)
    F[LOAD_FEATURES + ["target"]] /= scale
    return F, scale


def pooled_forecast_matrix(load: pd.Series, other_loads, kind: str = "rf", horizon: int = 24) -> np.ndarray:
    """Forecasts for `load` (shape hours x horizon, for mpc()) from a model trained on `other_loads` (a list of
    the other homes' load series, full year). The home's own load is never used for training."""
    tables = [_scaled_features(other, horizon)[0] for other in other_loads]
    train = pd.concat([F[F["origin"] >= 168] for F in tables])   # one week of history needed for the lags
    model = make_model(kind)
    if kind == "rf":
        model.set_params(n_estimators=50, max_samples=0.05)   # ~6 M rows: subsample each tree to keep it fast
    model.fit(train[FEATURES], train["target"])
    F, scale = _scaled_features(load, horizon)
    return np.clip(model.predict(F[FEATURES]) * scale, 0, None).reshape(len(load), horizon)


def test_mae(load: pd.Series, kind: str = "rf", horizon: int = 24) -> float:
    """Plan split: train on forecasts made Jan-Aug, report MAE (kWh) on forecasts made Nov-Dec."""
    F = _features(load, horizon)
    month = load.index.month[F["origin"]]
    train, test = (F["origin"] >= 168) & (month <= 8), month >= 11
    model = make_model(kind).fit(F.loc[train, FEATURES], F.loc[train, "target"])
    return float(np.mean(np.abs(model.predict(F.loc[test, FEATURES]) - F.loc[test, "target"])))

