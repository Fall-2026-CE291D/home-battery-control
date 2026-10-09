"""
Compare Open-Meteo and NASA POWER weather for Oakland, 2018.

Reference = the NREL weather file for Alameda County (irradiance from NREL's NSRDB satellite
product, temperature from nearby weather stations). It is the closest thing to "measured" we have,
and it is the weather that drove the NREL load/PV simulation.

Outputs: data/checks/weather_comparison_summary.csv, data/checks/weather_comparison.png
Run after scripts/data_prep/1_build_dataset.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MAIN, CHECKS = ROOT / "data/main_2018", ROOT / "data/checks"
CHECKS.mkdir(parents=True, exist_ok=True)
W = pd.read_csv(MAIN / "weather_actual_2018.csv", parse_dates=["hour_start_pst"]).set_index("hour_start_pst")
L = pd.read_csv(MAIN / "load_pv_hourly_2018.csv", parse_dates=["hour_start_pst"])
pv = L[L.has_pv == 1].groupby("hour_start_pst").pv_kwh.mean()  # avg of the 15 PV homes

def stats(x, ref, mask=None):
    d = pd.concat([x, ref], axis=1).dropna()
    if mask is not None:
        d = d[mask.reindex(d.index).fillna(False)]
    e = d.iloc[:, 0] - d.iloc[:, 1]
    return dict(n=len(d), corr=d.iloc[:, 0].corr(d.iloc[:, 1]), bias=e.mean(),
                mae=e.abs().mean(), rmse=np.sqrt((e ** 2).mean()))

day = W.nrel_ghi_wm2 > 0
rows = []
for src in ["om", "nasa"]:
    for var, ref, mask, unit in [("temp_c", "nrel_temp_c", None, "°C"),
                                 ("rh_pct", "nrel_rh_pct", None, "%"),
                                 ("wind_ms", "nrel_wind_ms", None, "m/s"),
                                 ("ghi_wm2", "nrel_ghi_wm2", day, "W/m2 (daytime hours)"),
                                 ("dni_wm2", "nrel_dni_wm2", day, "W/m2 (daytime hours)"),
                                 ("dhi_wm2", "nrel_dhi_wm2", day, "W/m2 (daytime hours)")]:
        s = stats(W[f"{src}_{var}"], W[ref], mask)
        rows.append(dict(source=src, variable=var, unit=unit, **s))
    # daily solar energy (kWh/m2/day): what matters for "how much PV tomorrow"
    dd = W[[f"{src}_ghi_wm2", "nrel_ghi_wm2"]].resample("D").sum() / 1000
    s = stats(dd.iloc[:, 0], dd.iloc[:, 1])
    rows.append(dict(source=src, variable="daily_ghi", unit="kWh/m2/day", **s))
    # how well GHI explains simulated PV output (reference GHI scores ~0.99 by construction)
    rows.append(dict(source=src, variable="corr_with_pv_output", unit="-",
                     n=len(pv), corr=W[f"{src}_ghi_wm2"].reindex(pv.index).corr(pv)))
S = pd.DataFrame(rows)
S.to_csv(CHECKS / "weather_comparison_summary.csv", index=False, float_format="%.3f")
print(S.round(3).to_string(index=False))
print("annual GHI kWh/m2:", {c: round(W[c].sum() / 1000) for c in ["nrel_ghi_wm2", "om_ghi_wm2", "nasa_ghi_wm2"]})

# Figure: a cloudy + a clear week, and daily GHI scatter
fig, ax = plt.subplots(3, 1, figsize=(11, 10))
for a, (s, e, title) in zip(ax[:2], [("2018-01-06", "2018-01-13", "January week (storms)"),
                                     ("2018-06-10", "2018-06-17", "June week (clear/fog)")]):
    w = W.loc[s:e]
    a.plot(w.index, w.nrel_ghi_wm2, color="k", lw=2, label="NREL (reference)")
    a.plot(w.index, w.om_ghi_wm2, color="#2a7ab9", lw=1.3, label="Open-Meteo")
    a.plot(w.index, w.nasa_ghi_wm2, color="#d9822b", lw=1.3, label="NASA POWER")
    a.set_title(f"Hourly GHI, {title}"); a.set_ylabel("W/m²"); a.legend(loc="upper right", frameon=False)
dd = W[["nrel_ghi_wm2", "om_ghi_wm2", "nasa_ghi_wm2"]].resample("D").sum() / 1000
ax[2].scatter(dd.nrel_ghi_wm2, dd.om_ghi_wm2, s=10, color="#2a7ab9", label="Open-Meteo")
ax[2].scatter(dd.nrel_ghi_wm2, dd.nasa_ghi_wm2, s=10, color="#d9822b", label="NASA POWER")
m = dd.max().max(); ax[2].plot([0, m], [0, m], color="gray", lw=1)
ax[2].set_xlabel("NREL daily GHI (kWh/m²/day)"); ax[2].set_ylabel("source daily GHI")
ax[2].set_title("Daily solar energy vs reference (closer to the line = better)"); ax[2].legend(frameon=False)
fig.tight_layout(); fig.savefig(CHECKS / "weather_comparison.png", dpi=130)
