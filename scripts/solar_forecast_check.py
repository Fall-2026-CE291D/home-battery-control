"""
first look: how good is the data-ahead weather-model solar forecast
compared with "tomorrow = today" (persistence)? Solar is per kW of panels (om_pv_est_kwh_per_kw); multiply by system size later.

Run from the repository root:  python scripts/solar_forecast_check.py
"""

from pathlib import Path
import sys
import numpy as np 

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)) 

from homebattery import data, forecasting

wf = data.weather_forecast()
wa = data.weather_actual()
print("forecast file columns:", list(wf.columns), "\n")

actual = wa["om_pv_est_kwh_per_kw"]
fc1 = wf["fc1_pv_est_kwh_per_kw"].reindex(actual.index)
persist = actual.shift(24).bfill() 
#same hour yesterday

day = wa["om_ghi_wm2"] > 0
#daytime hours only (night is always zero)

for name, f in [("persistence(tomorrow = today)", persist), ("fc1 weather forecast", fc1)]:
    err = (f - actual)[day]
    print(f"{name:32s} MAE{err.abs().mean():.3f} kWh per kW, daytime")

# The 24-hour forecast table that `MCP[solar_forecast] = ...` expects: `rows = hours` , columns = hours ahead )
# Here for a 5 kW system. 
# Built the same way as the persistence table, so the two are comparable. 
def from_series(fc):
    return lambda series, t, horizon: fc[np.clip(np.arange(t, t+horizon), 0, len(fc) -1)]

M_fc1 = 5 * forecasting.forecast_matrix(from_series(fc1.to_numpy()), actual.to_numpy())
print("\nfc1 forecast table for mpc():", M_fc1.shape)

blend = 0.5 * persist + 0.5 * fc1
err = (blend - actual)[day]
print(f"{'50/50 blend':32s} MAE {err.abs().mean():.3f}  RMSE {np.sqrt((err**2).mean()):.3f}")

# error by season (daytime MAE)
season = actual.index.month.map(lambda m: "summer" if 6 <= m <= 9 else "winter")
for name, f in [("persistence", persist), ("fc1", fc1), ("blend", blend)]:
    print(name, ((f - actual).abs()[day].groupby(season[day.to_numpy()]).mean()).round(3).to_dict())