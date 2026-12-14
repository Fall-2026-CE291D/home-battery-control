"""Replay the exact training episodes (same env RNG seeds) with action 0 = the rule, to get the rule's bill on
each episode that PPO/DQN/SAC saw in training. Writes one CSV per (algo, env)."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/home/claude/home-battery-control"); sys.path.insert(0, str(ROOT))
from homebattery import data, rl_env
from homebattery.rl_env import BatteryEnv, HomeYear

homes = data.home_ids(); test = homes[::3]; train = [h for h in homes if h not in test]
# Lf only enters obs and cancels in the rule's power (action 0) -> placeholder zeros are fine for this replay
for h in train:
    f = rl_env.FORECASTS / f"{h}.npz"
    if not f.exists():
        T = len(data.scenario(h, pv_kw=5.0, export="scaled", tariff="flex"))
        np.savez(f, pooled=np.zeros((T, 24)))
t0 = time.time(); years = [HomeYear(h) for h in train]; print("years built", round(time.time()-t0), "s", flush=True)

UP = Path("/mnt/user-data/uploads")
runs = [("sac", 0, UP / "results/sac_monitor.monitor.csv")]
runs += [(a, i, UP / f"rl_monitors_3M/{a}_monitor_{i}.monitor.csv") for a in ("ppo", "dqn") for i in range(8)]
out = []
for algo, i, path in runs:
    mon = pd.read_csv(path, skiprows=1)
    levels = 5 if algo == "dqn" else None
    env = BatteryEnv(years, seed=i, levels=levels, relative_to_rule=True)
    zero = 2 if levels else np.array([0.0], dtype=np.float32)   # DQN level index 2 of 5 = 0 kW deviation
    rule = []
    for k in range(len(mon)):
        env.reset(); done = False; tot = 0.0; home = env.y
        while not done:
            _, _, _, done, info = env.step(zero); tot += info["cost"]
        rule.append(tot)
    mon["rl_bill"] = -mon["r"]; mon["rule_bill"] = rule; mon["algo"] = algo; mon["env"] = i
    c = np.corrcoef(mon.rl_bill, mon.rule_bill)[0, 1]
    print(algo, i, len(mon), "episodes; corr(RL, rule) =", round(c, 3), "; mean RL", round(mon.rl_bill.mean(), 2),
          "rule", round(mon.rule_bill.mean(), 2), flush=True)
    out.append(mon)
pd.concat(out).to_csv("/home/claude/rl_curves/episodes_rl_vs_rule.csv", index=False)
