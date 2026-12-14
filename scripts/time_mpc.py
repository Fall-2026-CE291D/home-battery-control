"""Time MPC for one home-year (home 1879, case A) with the same forecasts the SAC agent saw.
Run from the repository root:  python -u scripts/time_mpc.py | tee results/time_mpc_log.txt
"""
from pathlib import Path
import sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import simulator, metrics            # noqa: E402
from homebattery.controllers import mpc               # noqa: E402
from homebattery.rl_env import HomeYear               # noqa: E402

home = 1879
y = HomeYear(home)                 # same case, forecasts and prices as the RL environment (setup, not timed)
b = simulator.Battery()

t0 = time.perf_counter()
mpc_bill = metrics.bill(simulator.simulate(mpc(b, y.Lf, y.Sf), y.d, b))
mpc_time = time.perf_counter() - t0

print(f"home {home}: MPC bill ${mpc_bill:.1f}  (expected about $129.4)")
print(f"MPC time for one home-year: {mpc_time/60:.2f} minutes")
print(f"MPC time per decision: {mpc_time / len(y.d) * 1000:.1f} milliseconds  ({len(y.d)} hourly decisions)")