"""
Annual bill of one home under MPC with three solar forecasts: actual (perfect), persistence
("tomorrow = today"), and our random forest using the day-ahead weather forecast
(forecasting.solar_forecast_matrix). Next to no battery, rule-based and perfect foresight.

Load: pooled random forest trained on the other homes only (forecasting.pooled_forecast_matrix).
The other load forecasts are commented out on purpose, so they can be compared later.
Prices: tomorrow's prices known from 4 PM (mpc default). Battery: 10 kWh / 5 kW.
Gap closed = share of the bill gap between persistence and actual solar that the RF forecast closes.

Run from the repository root:  python scripts/solar_forecast_bills.py [bldg_id] [pv_kw]   (about 3 minutes)
"""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import data, metrics, simulator, forecasting as fc  # noqa: E402
from homebattery.controllers import mpc, perfect_foresight, rule_based  # noqa: E402

if __name__ == "__main__":
    home = int(sys.argv[1]) if len(sys.argv) > 1 else 1879
    pv = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    d, b = data.scenario(home, pv_kw=pv), simulator.Battery()
    L = d["L"]
    others = [data.load(h) for h in data.home_ids() if h != home]
    load_fc = {"pooled RF": fc.pooled_forecast_matrix(L, others)}
                #"actual": None,
              # "persistence": fc.forecast_matrix(fc.persistence, L),
              # "per-home RF": fc.ml_forecast_matrix(L, "rf"),
               
    wf = data.weather_forecast()
    wa = data.weather_actual()
    assert d.index.equals(wa.index) and d.index.equals(wf.index), "weather and home data hours don't line up"
    solar_fc = {
        "actual": None, 
        "persistence": fc.forecast_matrix(fc.persistence, d["S"]), 
        "RF": pv * fc.solar_forecast_matrix(wa["om_pv_est_kwh_per_kw"],
                                                wf["fc1_pv_est_kwh_per_kw"], 
                                                wf["fc1_cloud_pct"])}
    bill = lambda controller: metrics.bill(simulator.simulate(controller, d, b))

    print(f"home {home}, solar {pv:g} kW, battery {b.capacity_kwh:g} kWh")
    print(f"no battery         {metrics.bill(simulator.no_battery(d)):7.1f}")
    print(f"rule-based         {bill(rule_based):7.1f}")
    print(f"perfect foresight  {bill(perfect_foresight(d, b)):7.1f}")
    truth = np.stack([L.to_numpy()[np.minimum(np.arange(t, t + 24), len(L) - 1)] for t in range(len(L))])
    bills_solar = {}
    for lname, M in load_fc.items():
        mae = 0.0 if M is None else float(np.mean(np.abs(M[168:] - truth[168:])))
        for sname, S in solar_fc.items():
            bills_solar[sname] = bill(mpc(b, M, S))
        bills = "  ".join(f"solar {sname}: {bills_solar[sname]:7.1f}" for sname in solar_fc)
        print(f"MPC, load {lname:12s} (MAE {mae:.3f})  {bills}")

    gap_percent = 100*(bills_solar["RF"] - bills_solar["persistence"])/(bills_solar["actual"] - bills_solar["persistence"])
    print(f"RF gap closed {gap_percent:.1f}% of the gap between persistence to MPC with actual solar forecast")