"""
Step 2: does a better solar forecast lower the bill? MPC annual bills for all 30 homes with three solar
forecasts, next to no battery, rule-based and perfect foresight.

Solar forecasts: actual (perfect), persistence ("tomorrow = today"), and a random forest using the day-ahead
weather forecast (forecasting.solar_forecast_matrix; trained once, since solar per kW is the same for every
home). Load: pooled random forest trained on the other 29 homes. Battery 10 kWh / 5 kW.
Cases: 5 kW solar without selling, and 5 kW with selling (case A, Flex x NBT/E-ELEC ratio).

Output: results/solar_grid.csv (one row per home, case and controller) and medians over homes.
Run from the repository root:  python scripts/solar_grid.py   (about 10 minutes with 5 workers)
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import data, metrics, simulator, forecasting as fc  # noqa: E402
from homebattery.controllers import mpc, perfect_foresight, rule_based  # noqa: E402

CASES = [(5.0, False), (5.0, "scaled")]
OUT = ROOT / "results"


def run_home_solar(home, solar_pv):
    L = data.load(home)
    load_fc = {"pooled RF": fc.pooled_forecast_matrix(L, [data.load(h) for h in data.home_ids() if h != home])}
             #  "actual": None,
             #  "persistence": fc.forecast_matrix(fc.persistence, L),
             #  "per-home RF": fc.ml_forecast_matrix(L, "rf"),
               
    b, rows = simulator.Battery(), []
    for pv, export in CASES:
        d = data.scenario(home, pv_kw=pv, export=export)
        case = dict(bldg_id=home, pv_kw=pv, export=bool(export))
        bill = lambda controller: metrics.bill(simulator.simulate(controller, d, b))
        rows.append({**case, "controller": "no battery", "bill": metrics.bill(simulator.no_battery(d))})
        rows.append({**case, "controller": "rule-based", "bill": bill(rule_based)})
        rows.append({**case, "controller": "perfect foresight", "bill": bill(perfect_foresight(d, b))})
        solar_fc = {"actual": None, "persistence": fc.forecast_matrix(fc.persistence, d["S"]), "RF": pv * solar_pv} 
        for lname, M in load_fc.items():
            for sname, S in solar_fc.items():
                rows.append({**case, "controller": "MPC", "load_forecast": lname, "solar_forecast": sname,
                             "bill": bill(mpc(b, M, S))})
    print(f"home {home} done", flush=True)
    return rows


if __name__ == "__main__":
    wa = data.weather_actual()
    wf = data.weather_forecast()
    solar_per_kw = fc.solar_forecast_matrix(wa["om_pv_est_kwh_per_kw"], wf["fc1_pv_est_kwh_per_kw"], wf["fc1_cloud_pct"])
    homes = data.home_ids()
    with ProcessPoolExecutor(max_workers=5) as pool:          # each worker also trains random forests on all cores
        df = pd.DataFrame([r for rows in pool.map(run_home_solar, homes, [solar_per_kw] * len(homes)) for r in rows])
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "solar_grid.csv", index=False, float_format="%.2f")

    keys = ["bldg_id", "pv_kw", "export"]
    ref = df[df["controller"] != "MPC"].pivot_table(index=keys, columns="controller", values="bill")
    m = df[df["controller"] == "MPC"].join(ref, on=keys)
    m["vs_rule"] = m["rule-based"] - m["bill"]                 # > 0: MPC beats the rule ($/year)
    m["share_of_headroom"] = m["vs_rule"] / (m["rule-based"] - m["perfect foresight"])
    m["beats_rule"] = m["vs_rule"] > 0
    print("\nheadroom (rule - perfect foresight), median $/year")
    print((ref["rule-based"] - ref["perfect foresight"]).groupby(["pv_kw", "export"]).median().round(1).to_string())
    print("\nMPC vs rule: median $/year saved over the rule, share of headroom, homes where MPC beats the rule")
    print(m.groupby(["pv_kw", "export", "solar_forecast", "load_forecast"])
           .agg(vs_rule=("vs_rule", "median"), share=("share_of_headroom", "median"), beats=("beats_rule", "sum"))
           .round(2).to_string())
