"""Compare per-home vs pooled (global) random forest load forecasts across the 30 homes.

A) time split: train on forecasts made Jan-Aug, MAE on forecasts made Nov-Dec
   local: own home | global: all 30 homes | global_norm: all 30, load / own Jan-Aug mean | unseen_norm: other 29 homes
B) full year (origins from day 8): local = own home, other two-month blocks | unseen_norm = other 29 homes, full year
   (unseen_norm = forecasting.pooled_forecast_matrix)

Output: results/forecast_global_vs_local.csv (MAE per home) and median summaries.
Run from the repository root:  python scripts/forecast_global_vs_local.py   (about 1 hour)
"""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import data, forecasting as fc  # noqa: E402

FEAT = fc.FEATURES
LAGS = fc.LOAD_FEATURES
OUT = ROOT / "results"


def rf(max_samples=None, n=100):
    return RandomForestRegressor(n_estimators=n, min_samples_leaf=5, max_features=0.5, max_samples=max_samples,
                                 n_jobs=-1, random_state=0)


t0 = time.time()
homes = data.home_ids()
tables = {}
for h in homes:
    L = data.load(h)
    F = fc._features(L)
    F["home"] = h
    F["month"] = L.index.month[F["origin"]]
    F["scale"] = L[L.index.month <= 8].mean()            # known in real time (Jan-Aug)
    F["persist"] = F["lag_24h"]
    tables[h] = F
ALL = pd.concat(tables.values(), ignore_index=True)
ALL = ALL[ALL["origin"] >= 168]
norm = ALL.copy()
for c in LAGS + ["target"]:
    norm[c] = norm[c] / norm["scale"]
print(f"features ready {time.time()-t0:.0f}s, rows {len(ALL)}", flush=True)

train_A, test_A = ALL["month"] <= 8, ALL["month"] >= 11
res = {h: {} for h in homes}
mae = lambda pred, rows: float(np.mean(np.abs(pred - ALL.loc[rows, "target"].to_numpy())))

# A) time split
for h in homes:
    te = test_A & (ALL["home"] == h)
    res[h]["A_persist"] = mae(ALL.loc[te, "persist"].to_numpy(), te)
    m = rf().fit(ALL.loc[train_A & (ALL["home"] == h), FEAT], ALL.loc[train_A & (ALL["home"] == h), "target"])
    res[h]["A_local"] = mae(m.predict(ALL.loc[te, FEAT]), te)
print(f"A local done {time.time()-t0:.0f}s", flush=True)
g = rf(max_samples=0.1).fit(ALL.loc[train_A, FEAT], ALL.loc[train_A, "target"])
gn = rf(max_samples=0.1).fit(norm.loc[train_A, FEAT], norm.loc[train_A, "target"])
for h in homes:
    te = test_A & (ALL["home"] == h)
    res[h]["A_global"] = mae(g.predict(ALL.loc[te, FEAT]), te)
    res[h]["A_global_norm"] = mae(gn.predict(norm.loc[te, FEAT]) * ALL.loc[te, "scale"].to_numpy(), te)
print(f"A global done {time.time()-t0:.0f}s", flush=True)
for h in homes:
    tr, te = train_A & (ALL["home"] != h), test_A & (ALL["home"] == h)
    m = rf(max_samples=0.1, n=50).fit(norm.loc[tr, FEAT], norm.loc[tr, "target"])
    res[h]["A_unseen_norm"] = mae(m.predict(norm.loc[te, FEAT]) * ALL.loc[te, "scale"].to_numpy(), te)
print(f"A unseen done {time.time()-t0:.0f}s", flush=True)

# B) full year
for h in homes:
    rows = ALL["home"] == h
    res[h]["B_persist"] = mae(ALL.loc[rows, "persist"].to_numpy(), rows)
    M = fc.ml_forecast_matrix(data.load(h), "rf")             # local, two-month blocks
    res[h]["B_local"] = mae(M.reshape(-1)[ALL.loc[rows, "origin"].to_numpy() * 24 + ALL.loc[rows, "lead"].to_numpy()], rows)
    m = rf(max_samples=0.05, n=50).fit(norm.loc[~rows, FEAT], norm.loc[~rows, "target"])
    res[h]["B_unseen_norm"] = mae(m.predict(norm.loc[rows, FEAT]) * ALL.loc[rows, "scale"].to_numpy(), rows)
print(f"B done {time.time()-t0:.0f}s", flush=True)

R = pd.DataFrame(res).T
OUT.mkdir(exist_ok=True)
R.to_csv(OUT / "forecast_global_vs_local.csv")
rel = R.filter(like="A_").div(R["A_persist"], axis=0)
relB = R.filter(like="B_").div(R["B_persist"], axis=0)
print("\nMAE (kWh), median over 30 homes\n", R.median().round(3).to_string())
print("\nMAE relative to 'tomorrow = today', median\n", pd.concat([rel, relB], axis=1).median().round(3).to_string())
print("\nhomes where each beats local (A):", {c: int((R[c] < R["A_local"]).sum()) for c in ["A_global", "A_global_norm", "A_unseen_norm"]})
print("homes where unseen_norm beats local (B):", int((R["B_unseen_norm"] < R["B_local"]).sum()))
