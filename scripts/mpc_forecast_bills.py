"""
Annual bill of one home under MPC with each load forecast, next to the rule-based controller and perfect foresight.

Load forecasts: actual (perfect), persistence ("tomorrow = today"), per-home random forest (two-month cross-fit),
pooled random forest trained on the other homes only (forecasting.pooled_forecast_matrix).
Solar: actual, or persistence. Prices: actual (known day-ahead). Battery: 10 kWh / 5 kW.

Run from the repository root:  python scripts/mpc_forecast_bills.py [bldg_id] [pv_kw]   (about 2 minutes)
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
    load_fc = {"actual": None,
               "persistence": fc.forecast_matrix(fc.persistence, L),
               "per-home RF": fc.ml_forecast_matrix(L, "rf"),
               "pooled RF": fc.pooled_forecast_matrix(L, others)}
    solar_fc = {"actual": None, "persistence": fc.forecast_matrix(fc.persistence, d["S"])}
    bill = lambda controller: metrics.bill(simulator.simulate(controller, d, b))

    print(f"home {home}, solar {pv:g} kW, battery {b.capacity_kwh:g} kWh")
    print(f"no battery         {metrics.bill(simulator.no_battery(d)):7.1f}")
    print(f"rule-based         {bill(rule_based):7.1f}")
    print(f"perfect foresight  {bill(perfect_foresight(d, b)):7.1f}")
    truth = np.stack([L.to_numpy()[np.minimum(np.arange(t, t + 24), len(L) - 1)] for t in range(len(L))])
    for lname, M in load_fc.items():
        mae = 0.0 if M is None else float(np.mean(np.abs(M[168:] - truth[168:])))
        bills = "  ".join(f"solar {sname}: {bill(mpc(b, M, S)):7.1f}" for sname, S in solar_fc.items())
        print(f"MPC, load {lname:12s} (MAE {mae:.3f})  {bills}")
