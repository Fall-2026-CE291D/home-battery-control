"""
Weather forecasts for the ML / MPC part.

Why: a real controller only knows tomorrow's weather FORECAST, not the actual weather.
Training or running MPC on actual weather makes predictions unrealistically good.

1) Real day-ahead forecasts, Oakland, 2024-03-01 .. 2026-10-07 (Open-Meteo Previous Runs API)
   fc1_* = forecast made about 1 day earlier, fc2_* = about 2 days earlier.
   Stored next to the actual weather (Open-Meteo archive) for the same hours.
   -> data/recent_2024_2026/weather_actual_and_forecast_2024_2026.csv

2) Synthetic forecasts for 2018 (real 2018 forecasts are not available at hourly resolution).
   For every 2018 day, pick a random day of the same month from 2024-2026 and add that day's
   real forecast error (forecast - actual, hour by hour) to the 2018 actual weather.
   This keeps realistic error size, daily shape and seasonality.
   -> data/main_2018/weather_forecast_2018_synthetic.csv

Both files include PV per kW computed the same way as in 1_build_dataset.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/weather"
MAIN, RECENT, CHECKS = ROOT / "data/main_2018", ROOT / "data/recent_2024_2026", ROOT / "data/checks"
CHECKS.mkdir(parents=True, exist_ok=True)
SEED = 42
VARS = {"temperature_2m": "temp_c", "relative_humidity_2m": "rh_pct", "cloud_cover": "cloud_pct",
        "shortwave_radiation": "ghi_wm2", "direct_normal_irradiance": "dni_wm2",
        "diffuse_radiation": "dhi_wm2", "global_tilted_irradiance": "poa_20deg_south_wm2"}


def pv_per_kw(poa, temp):
    t_cell = temp + poa / 800 * (45 - 20)
    return (poa / 1000 * (1 - 0.004 * (t_cell - 25)) * 0.86).clip(lower=0)


def to_pst_hour_start(t_utc):
    # Open-Meteo stamps hourly values at the END of the hour (radiation = mean of preceding hour)
    return t_utc - pd.Timedelta(hours=9)


# ---- 1) real forecasts 2024-2026 ----
A = pd.read_csv(RAW / "openmeteo_oakland_hourly_2024_2026_utc.csv", parse_dates=["time_utc"])
F = pd.read_csv(RAW / "openmeteo_oakland_dayahead_forecast_2024_2026_utc.csv", parse_dates=["time_utc"])
A = A.rename(columns={k: "om_" + v for k, v in VARS.items()}).rename(columns={
    "dew_point_2m": "om_dewpoint_c", "precipitation": "om_precip_mm", "wind_speed_10m": "om_wind_ms"})
ren = {}
for k, v in VARS.items():
    ren[f"{k}_previous_day1"] = "fc1_" + v
    ren[f"{k}_previous_day2"] = "fc2_" + v
F = F.rename(columns=ren)
M = A.merge(F, on="time_utc", how="inner")
M.insert(0, "hour_start_pst", to_pst_hour_start(M.pop("time_utc")))
for p in ["om", "fc1", "fc2"]:
    M[f"{p}_pv_est_kwh_per_kw"] = pv_per_kw(M[f"{p}_poa_20deg_south_wm2"], M[f"{p}_temp_c"])
M.to_csv(RECENT / "weather_actual_and_forecast_2024_2026.csv", index=False, float_format="%.3f")

# forecast quality summary
rows = []
day = M.om_ghi_wm2 > 0
for v in ["temp_c", "rh_pct", "cloud_pct", "ghi_wm2", "pv_est_kwh_per_kw"]:
    for p in ["fc1", "fc2"]:
        mk = day if v in ("ghi_wm2", "pv_est_kwh_per_kw") else slice(None)
        e = (M[f"{p}_{v}"] - M[f"om_{v}"])[mk]
        rows.append(dict(variable=v, forecast=p, corr=M[f"{p}_{v}"].corr(M[f"om_{v}"]),
                         bias=e.mean(), mae=e.abs().mean(), rmse=np.sqrt((e ** 2).mean())))
d = M.set_index("hour_start_pst")[["om_pv_est_kwh_per_kw", "fc1_pv_est_kwh_per_kw"]].resample("D").sum()
rows.append(dict(variable="daily_pv_kwh_per_kw", forecast="fc1", corr=d.corr().iloc[0, 1],
                 bias=(d.iloc[:, 1] - d.iloc[:, 0]).mean(), mae=(d.iloc[:, 1] - d.iloc[:, 0]).abs().mean(),
                 rmse=np.sqrt(((d.iloc[:, 1] - d.iloc[:, 0]) ** 2).mean())))
pd.DataFrame(rows).to_csv(CHECKS / "forecast_error_summary.csv", index=False, float_format="%.3f")

# ---- 2) synthetic forecasts for 2018 ----
W18 = pd.read_csv(MAIN / "weather_actual_2018.csv", parse_dates=["hour_start_pst"])
base_cols = [f"om_{v}" for v in VARS.values()]
E = M[["hour_start_pst"]].copy()
for p in ["fc1", "fc2"]:
    for v in VARS.values():
        E[f"{p}_err_{v}"] = M[f"{p}_{v}"] - M[f"om_{v}"]
E["date"] = E.hour_start_pst.dt.normalize()
E["hour"] = E.hour_start_pst.dt.hour
E = E[E.groupby("date").hour.transform("size") == 24]  # complete days only
err_days = {m: g for m, g in E.groupby(E.date.dt.month)}

rng = np.random.default_rng(SEED)
W18["date"] = W18.hour_start_pst.dt.normalize()
out = []
for date, g in W18.groupby("date"):
    pool = err_days[date.month]
    pick = rng.choice(pool.date.unique())
    e = pool[pool.date == pick].sort_values("hour").reset_index(drop=True)
    g = g.sort_values("hour_start_pst").reset_index(drop=True)
    r = g[["hour_start_pst"] + base_cols].copy()
    r["error_source_date"] = pd.Timestamp(pick).date()
    for p in ["fc1", "fc2"]:
        for v in VARS.values():
            r[f"{p}_{v}"] = g[f"om_{v}"] + e[f"{p}_err_{v}"]
    out.append(r)
S = pd.concat(out, ignore_index=True)
for p in ["fc1", "fc2"]:
    for v in ["ghi_wm2", "dni_wm2", "dhi_wm2", "poa_20deg_south_wm2"]:
        S[f"{p}_{v}"] = S[f"{p}_{v}"].clip(lower=0).where(S["om_ghi_wm2"] > 0, 0)  # no sun at night
    for v in ["rh_pct", "cloud_pct"]:
        S[f"{p}_{v}"] = S[f"{p}_{v}"].clip(0, 100)
for p in ["om", "fc1", "fc2"]:
    S[f"{p}_pv_est_kwh_per_kw"] = pv_per_kw(S[f"{p}_poa_20deg_south_wm2"], S[f"{p}_temp_c"])
assert len(S) == 8760
S.to_csv(MAIN / "weather_forecast_2018_synthetic.csv", index=False, float_format="%.3f")

print("real forecasts:", len(M), "hours", M.hour_start_pst.min(), "->", M.hour_start_pst.max())
print(pd.DataFrame(rows).round(3).to_string(index=False))
e18 = (S.fc1_pv_est_kwh_per_kw - S.om_pv_est_kwh_per_kw)[S.om_ghi_wm2 > 0]
print("2018 synthetic fc1 PV MAE per kW (daytime):", round(e18.abs().mean(), 3))
