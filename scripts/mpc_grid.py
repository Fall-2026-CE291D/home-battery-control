"""
MPC annual bills for all 30 homes, by load forecast and solar forecast, next to rule-based and perfect foresight.

Cases (name: solar kW, selling, tariff):
    5kW    5 kW, no selling, Flex
    3kW    3 kW, no selling, Flex
    5kW-A  5 kW, selling case A (Flex x NBT/E-ELEC ratio)
    5kW-B  5 kW, selling case B (today's solar tariff: E-ELEC time-of-use + NBT export credit)
Load forecasts: actual (perfect), persistence ("tomorrow = today"), per-home random forest (two-month cross-fit),
pooled random forest trained on the other 29 homes. Solar: actual, or persistence. Battery: 10 kWh / 5 kW.
Tomorrow's prices are known from 4 PM (mpc default).

Output: results/mpc_grid.csv (one row per home, case and controller) and a summary of medians over homes.
Run from the repository root:  python scripts/mpc_grid.py [case ...]
Given case names, only those are run and their rows in results/mpc_grid.csv are replaced.

The load forecasts do not depend on the case, so they are computed once and saved in results/forecasts/
(about 30 minutes; delete that folder after changing the forecasting code). Each case then takes a few minutes.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import data, metrics, simulator, forecasting as fc  # noqa: E402
from homebattery.controllers import mpc, perfect_foresight, rule_based  # noqa: E402

CASES = {"5kW": (5.0, False, "flex"), "3kW": (3.0, False, "flex"),
         "5kW-A": (5.0, "scaled", "flex"), "5kW-B": (5.0, "nbt", "eelec")}
OUT = ROOT / "results"
FORECASTS = OUT / "forecasts"


def save_load_forecasts(home):
    """Compute and save one home's load forecasts (memory-heavy: the pooled model trains on ~6 M rows)."""
    path = FORECASTS / f"{home}.npz"
    if not path.exists():
        L = data.load(home)
        others = [data.load(h) for h in data.home_ids() if h != home]
        tmp = FORECASTS / f"{home}.tmp.npz"                   # renamed when complete, so a stopped run leaves no half file
        np.savez_compressed(tmp, persistence=fc.forecast_matrix(fc.persistence, L),
                            per_home=fc.ml_forecast_matrix(L, "rf"), pooled=fc.pooled_forecast_matrix(L, others))
        tmp.replace(path)
        print(f"forecasts for home {home} saved", flush=True)


def run_home(home, cases):
    saved = np.load(FORECASTS / f"{home}.npz")
    load_fc = {"actual": None, "persistence": saved["persistence"], "per-home RF": saved["per_home"],
               "pooled RF": saved["pooled"]}
    b, rows = simulator.Battery(), []
    for name in cases:
        pv, export, tariff = CASES[name]
        d = data.scenario(home, pv_kw=pv, export=export, tariff=tariff)
        case = dict(bldg_id=home, case=name, pv_kw=pv, export=bool(export), tariff=tariff)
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
    cases = sys.argv[1:] or list(CASES)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:          # few workers: each one trains forests on all cores
        list(pool.map(save_load_forecasts, data.home_ids()))
    with ProcessPoolExecutor(max_workers=8) as pool:          # MPC runs are light
        df = pd.DataFrame([r for rows in pool.map(partial(run_home, cases=cases), data.home_ids()) for r in rows])
    OUT.mkdir(exist_ok=True)
    path = OUT / "mpc_grid.csv"
    if sys.argv[1:] and path.exists():                         # keep the other cases' rows from earlier runs
        old = pd.read_csv(path)
        df = pd.concat([old[~old["case"].isin(cases)], df], ignore_index=True)
    df.to_csv(path, index=False, float_format="%.2f")

    keys = ["bldg_id", "case"]
    ref = df[df["controller"] != "MPC"].pivot_table(index=keys, columns="controller", values="bill")
    m = df[df["controller"] == "MPC"].join(ref, on=keys)
    m["vs_rule"] = m["rule-based"] - m["bill"]                 # > 0: MPC beats the rule ($/year)
    m["share_of_headroom"] = m["vs_rule"] / (m["rule-based"] - m["perfect foresight"])
    m["beats_rule"] = m["vs_rule"] > 0
    print("\nheadroom (rule - perfect foresight), median $/year")
    print((ref["rule-based"] - ref["perfect foresight"]).groupby("case").median().round(1).to_string())
    print("\nMPC vs rule: median $/year saved over the rule, share of headroom, homes where MPC beats the rule")
    print(m.groupby(["case", "solar_forecast", "load_forecast"])
           .agg(vs_rule=("vs_rule", "median"), share=("share_of_headroom", "median"), beats=("beats_rule", "sum"))
           .round(2).to_string())
