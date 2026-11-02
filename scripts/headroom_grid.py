"""
How much room is there for smarter control? For every home and size, compare the rule-based controller with the
perfect-foresight LP (the best any controller could do).

Grid: 30 homes x solar 3/5/8 kW x battery 5/10/15 kWh (5 kW power, starts half full) x selling off/on.
headroom_usd = rule-based bill - perfect-foresight bill (the most MPC or RL could still save per year).

Output: results/headroom_grid.csv and a summary table printed by size (medians over homes).
Run from the repository root:  python scripts/headroom_grid.py   (about 1 minute)
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import data, metrics, simulator  # noqa: E402
from homebattery.controllers import perfect_foresight, rule_based  # noqa: E402

PV_KW, CAP_KWH, EXPORT = (3, 5, 8), (5, 10, 15), (False, True)
OUT = ROOT / "results"


def run(case):
    bldg_id, pv, cap, export = case
    d = data.scenario(bldg_id, pv_kw=pv, export=export)
    b = simulator.Battery(capacity_kwh=cap, soc0_kwh=cap / 2)
    none = metrics.bill(simulator.no_battery(d))
    rule = metrics.bill(simulator.simulate(rule_based, d, b))
    best = metrics.bill(simulator.simulate(perfect_foresight(d, b), d, b))
    return dict(bldg_id=bldg_id, pv_kw=pv, battery_kwh=cap, export=export, bill_no_battery=none,
                bill_rule=rule, bill_perfect=best, saving_rule=none - rule, saving_perfect=none - best,
                headroom_usd=rule - best, rule_share=(none - rule) / (none - best))


if __name__ == "__main__":
    cases = list(product(data.home_ids(), PV_KW, CAP_KWH, EXPORT))
    with ProcessPoolExecutor() as pool:
        df = pd.DataFrame(pool.map(run, cases, chunksize=4))
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "headroom_grid.csv", index=False, float_format="%.2f")
    summary = (df.groupby(["export", "pv_kw", "battery_kwh"])
                 [["saving_rule", "saving_perfect", "headroom_usd", "rule_share"]].median().round(2))
    print(summary.to_string())
