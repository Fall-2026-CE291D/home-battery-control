"""
MPC annual bills for all 30 homes, by load forecast and solar forecast, next to rule-based and perfect foresight.

Cases: solar 5 kW and 3 kW without selling, and 5 kW with selling (case A, Flex x NBT/E-ELEC ratio).
Load forecasts: actual (perfect), persistence ("tomorrow = today"), per-home random forest (two-month cross-fit),
pooled random forest trained on the other 29 homes. Solar: actual, or persistence. Battery: 10 kWh / 5 kW.
Tomorrow's prices are known from 4 PM (mpc default).

Output: results/mpc_grid.csv (one row per home, case and controller) and a summary of medians over homes.
Run from the repository root:  python scripts/mpc_grid.py   (about 40 minutes on 10 cores)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import data, metrics, simulator, forecasting as fc  # noqa: E402
from homebattery.controllers import mpc, perfect_foresight, rule_based  # noqa: E402

CASES = [(5.0, False), (3.0, False), (5.0, "scaled")]
OUT = ROOT / "results"


def run_home(home):
    L = data.load(home)
    load_fc = {"actual": None,
               "persistence": fc.forecast_matrix(fc.persistence, L),
               "per-home RF": fc.ml_forecast_matrix(L, "rf"),
               "pooled RF": fc.pooled_forecast_matrix(L, [data.load(h) for h in data.home_ids() if h != home])}
    b, rows = simulator.Battery(), []
    for pv, export in CASES:
        d = data.scenario(home, pv_kw=pv, export=export)
        case = dict(bldg_id=home, pv_kw=pv, export=bool(export))
        bill = lambda controller: metrics.bill(simulator.simulate(controller, d, b))
        rows.append({**case, "controller": "no battery", "bill": metrics.bill(simulator.no_battery(d))})
        rows.append({**case, "controller": "rule-based", "bill": bill(rule_based)})
        rows.append({**case, "controller": "perfect foresight", "bill": bill(perfect_foresight(d, b))})
        solar_fc = {"actual": None, "persistence": fc.forecast_matrix(fc.persistence, d["S"])}
        for lname, M in load_fc.items():
            for sname, S in solar_fc.items():
                rows.append({**case, "controller": "MPC", "load_forecast": lname, "solar_forecast": sname,
                             "bill": bill(mpc(b, M, S))})
    print(f"home {home} done", flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:          # each worker also trains random forests on all cores
        df = pd.DataFrame([r for rows in pool.map(run_home, data.home_ids()) for r in rows])
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "mpc_grid.csv", index=False, float_format="%.2f")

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
