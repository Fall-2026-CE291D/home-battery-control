"""
MPC annual bills for all 30 homes, by load forecast and solar forecast, next to two rules and perfect foresight.
Rules: rule-based (charge with surplus solar, discharge on shortfall) and the time-of-use rule (keeps solar for the
4-9 PM peak; controllers.tou_rule).

Cases (name: solar kW, selling, tariff):
    5kW    5 kW, no selling, Flex
    3kW    3 kW, no selling, Flex
    5kW-A  5 kW, selling case A (Flex x NBT/E-ELEC ratio)
    5kW-B  5 kW, selling case B (today's solar tariff: E-ELEC time-of-use + NBT export credit)
Load forecasts: actual (perfect), persistence ("tomorrow = today"), per-home random forest (two-month cross-fit),
pooled random forest trained on the other 29 homes. Solar: actual, or persistence. Battery: 10 kWh / 5 kW.
Tomorrow's prices are known from 4 PM (mpc default).

Output: results/mpc_grid.csv (one row per home, case and controller) and a summary of medians over homes.
Run from the repository root:  python scripts/mpc_grid.py [--baselines-only] [case ...]
Given case names, only those are run and their rows in results/mpc_grid.csv are replaced. --baselines-only skips
MPC (minutes) and replaces only the no-battery, rule and perfect-foresight rows.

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
from homebattery.controllers import mpc, perfect_foresight, rule_based, tou_rule  # noqa: E402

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


def run_home(home, cases, with_mpc=True):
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
        rows.append({**case, "controller": "time-of-use rule", "bill": bill(tou_rule)})
        rows.append({**case, "controller": "perfect foresight", "bill": bill(perfect_foresight(d, b))})
        if not with_mpc:
            continue
        solar_fc = {"actual": None, "persistence": fc.forecast_matrix(fc.persistence, d["S"])}
        for lname, M in load_fc.items():
            for sname, S in solar_fc.items():
                rows.append({**case, "controller": "MPC", "load_forecast": lname, "solar_forecast": sname,
                             "bill": bill(mpc(b, M, S))})
    print(f"home {home} done", flush=True)
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    with_mpc = "--baselines-only" not in args
    cases = [a for a in args if a in CASES] or list(CASES)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    if with_mpc:
        with ProcessPoolExecutor(max_workers=3) as pool:      # few workers: each one trains forests on all cores
            list(pool.map(save_load_forecasts, data.home_ids()))
    with ProcessPoolExecutor(max_workers=8) as pool:          # MPC runs are light
        run = partial(run_home, cases=cases, with_mpc=with_mpc)
        df = pd.DataFrame([r for rows in pool.map(run, data.home_ids()) for r in rows])
    OUT.mkdir(exist_ok=True)
    path = OUT / "mpc_grid.csv"
    if args and path.exists():                                 # keep the rows this run did not recompute
        old = pd.read_csv(path)
        redone = old["case"].isin(cases) & (old["controller"].isin(df["controller"].unique()))
        df = pd.concat([old[~redone], df], ignore_index=True)
    df.to_csv(path, index=False, float_format="%.2f")

    keys = ["bldg_id", "case"]
    ref = df[df["controller"] != "MPC"].pivot_table(index=keys, columns="controller", values="bill")
    m = df[df["controller"] == "MPC"].join(ref, on=keys)
    m["vs_rule"] = m["rule-based"] - m["bill"]                 # > 0: MPC beats the rule ($/year)
    m["share_of_headroom"] = m["vs_rule"] / (m["rule-based"] - m["perfect foresight"])
    m["beats_rule"] = m["vs_rule"] > 0
    print("\nmedian $/year saved over the rule-based controller (headroom = perfect foresight)")
    base = pd.DataFrame({c: ref["rule-based"] - ref[c] for c in ["time-of-use rule", "perfect foresight"]})
    print(base.groupby("case").median().round(1).to_string())
    print("\nMPC vs rule: median $/year saved over the rule, share of headroom, homes where MPC beats the rule")
    print(m.groupby(["case", "solar_forecast", "load_forecast"])
           .agg(vs_rule=("vs_rule", "median"), share=("share_of_headroom", "median"), beats=("beats_rule", "sum"))
           .round(2).to_string())
    real = m[(m["load_forecast"] == "pooled RF") & (m["solar_forecast"] == "persistence")]
    vs_tou = real["time-of-use rule"] - real["bill"]
    print("\nrealistic MPC (pooled RF load, persistence solar) vs. time-of-use rule: median $/year, homes MPC wins")
    print(pd.DataFrame({"vs_tou": vs_tou, "wins": vs_tou > 0}).groupby(real["case"])
            .agg(vs_tou=("vs_tou", "median"), wins=("wins", "sum")).round(1).to_string())
