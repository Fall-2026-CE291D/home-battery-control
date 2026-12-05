"""
Step 3 final table: SAC (ent_coef 0.08, average of the 5 checkpoints 100k-500k) vs the rule, MPC and perfect
foresight on the 10 held-out test homes (case 5kW-A, same forecasts and price information for RL and MPC).

Inputs: results/sac_full_bills.npy (written by scripts/sac.py; rows = checkpoints, columns = test homes).
Rule / MPC (pooled RF load + persistence solar) / perfect bills: copied from results/solar_grid.csv (export=True).
Output: results/sac_full_test_bills.csv
Run from the repository root:  python scripts/sac_table.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

test = [1879, 52612, 102989, 191158, 213412, 267317, 300617, 380681, 479185, 502720]    # homes[::3]
rule    = np.array([165.82, 318.88,  -37.15, -12.47, 130.08,  -78.53, 404.90, -123.63, 582.25, 223.04])
mpc     = np.array([129.35, 291.90,  -95.43, -43.83,  95.37, -162.88, 343.11, -216.03, 564.56, 191.38])
perfect = np.array([111.26, 274.41, -109.97, -63.34,  81.17, -175.32, 316.90, -240.39, 540.90, 171.81])

bills = np.load(ROOT / "results" / "sac_full_bills.npy")        # shape (5 checkpoints, 10 homes)
print("shape:", bills.shape)
print("average bill at each checkpoint (100k..500k):", bills.mean(axis=1).round(1))
print("homes beating the rule at each checkpoint:   ", (bills < rule).sum(axis=1))

rl = bills.mean(axis=0)                                          # one RL bill per home: average over checkpoints

df = pd.DataFrame({"bldg_id": test, "rule": rule, "mpc": mpc, "perfect": perfect, "rl": rl,
                   "rl_best": bills.min(axis=0), "rl_worst": bills.max(axis=0)})
df["rl_vs_rule"] = df["rule"] - df["rl"]             # > 0: RL saves money compared with the rule
df["rl_vs_mpc"] = df["mpc"] - df["rl"]               # > 0: RL beats MPC
df["mpc_vs_rule"] = df["rule"] - df["mpc"]
df["perfect_vs_rule"] = df["rule"] - df["perfect"]
print()
print(df.round(1).to_string(index=False))

print("\nMedian $/year saved vs the rule (10 held-out homes):")
print(df[["rl_vs_rule", "mpc_vs_rule", "perfect_vs_rule"]].median().round(1).to_string())
print("Median RL vs MPC ($/year, > 0 = RL better):", round(df["rl_vs_mpc"].median(), 1))
print("Homes where RL beats the rule:", int((df["rl_vs_rule"] > 0).sum()), "of", len(df))
print("Homes where RL beats MPC:     ", int((df["rl_vs_mpc"] > 0).sum()), "of", len(df))

out = ROOT / "results" / "sac_full_test_bills.csv"
df.to_csv(out, index=False, float_format="%.2f")
print("\nsaved", out)