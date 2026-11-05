# Machine-Learning Forecasts and Predictive Control for Minimizing the Electricity Bill of a Home Solar-Battery System under Hourly Prices

Fall 2026 · CE291D (UC Berkeley) semester project

A California home with new rooftop solar and a battery buys electricity at PG&E's hourly prices. Every hour, a
controller decides how much to charge or discharge the battery so the annual bill is as low as possible, using
machine-learning forecasts of tomorrow's household load and solar output.
**Research question:** when do better forecasts and smarter control meaningfully increase savings?

![Project framework](docs/framework.png)

Full plan: [`docs/project_plan.md`](docs/project_plan.md) · data description: [`data/README.md`](data/README.md) · reports: [`docs/reports/`](docs/reports/)

## Where we are (Step 1, Nov 2026)

![Step 1 so far: forecast errors erase small gains; with selling, MPC beats the rule](docs/step1_flow.png)

### Results so far

Medians over the 30 homes, battery 10 kWh / 5 kW, one simulated year. "Room" = rule-based bill − best possible
bill (perfect foresight). MPC uses forecasts: pooled random forest for load, "tomorrow = today" for solar.

| Case | Room ($/yr) | MPC saves vs. rule ($/yr) | Homes where MPC wins |
|---|---|---|---|
| 5 kW solar, no selling (default) | 9 | −23 | 2 / 30 |
| 3 kW solar, no selling | 34 | −2 | 14 / 30 |
| 5 kW solar, selling (case A) | 63 | +37 | 30 / 30 |

- **Little room without selling.** 5 kW of solar covers most of a home's yearly use, so the simple rule is already
  within $9 of the best possible.
- **MPC itself works.** With actual load and solar it gets 90-98% of the room in every case.
- **Forecast errors erase small gains.** Without selling, MPC with forecasts loses to the rule; about half of the
  loss comes from the solar forecast (Step 2 target).
- **Pooled load forecast is best.** Trained on the other homes: error 14% below "tomorrow = today" (per-home
  models: 8%), and it works for a new home with no history.
- **With selling, smarter control pays.** MPC beats the rule in every home, keeping about two thirds of the room.

Caveats: loads are simulated (NREL ResStock); selling at Flex × NBT/E-ELEC ratio is our assumption (no real tariff
has hourly prices with selling, see [`docs/project_plan.md`](docs/project_plan.md)); the rule ignores prices, so
with selling a price-aware rule would be a fairer baseline.

Reproduce: `scripts/headroom_grid.py` (room by size, 1 min), `scripts/forecast_global_vs_local.py` (forecast
accuracy, 1 h), `scripts/mpc_grid.py` (MPC bills, 40 min); one home: `scripts/mpc_forecast_bills.py`.

## 1. Set up (once)

```bash
git clone https://github.com/Fall-2026-CE291D/home-battery-control.git
cd home-battery-control
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the data

Data are **not in git**. They are attached to the
[`data-v2` release](https://github.com/Fall-2026-CE291D/home-battery-control/releases/tag/data-v2):
`data-v2-main.zip` (everything Steps 1-4 need) and `data-v2-raw.zip` (original downloads, only to rebuild the data).

- **GitHub CLI:** install once (`brew install gh` on macOS, or [cli.github.com](https://cli.github.com)), log in once
  with `gh auth login` (GitHub.com → HTTPS → web browser), then:
  ```bash
  bash scripts/download_data.sh          # add --raw to also get data/raw/
  ```
- **By hand:** download `data-v2-main.zip` from the release page and unzip it into `data/`.

Check: `data/main_2018/` contains seven `.csv` files. Then run the tests: `python -m pytest -q`.

## 3. Use the code

Run everything from the repository root.

```python
from homebattery import data, simulator, metrics
from homebattery.controllers import rule_based

d = data.scenario(data.home_ids()[0], pv_kw=5)              # hourly L (load), S (solar), p (price) for 2018
base = simulator.no_battery(d)
run = simulator.simulate(rule_based, d, simulator.Battery()) # 10 kWh / 5 kW battery by default
print(metrics.bill(base), metrics.bill(run), metrics.savings(run, base))
```

| File | What it has | Add here |
|---|---|---|
| `homebattery/data.py` | Load a home's load, weather, forecasts and prices; `scenario(bldg_id, pv_kw)` | new data loaders |
| `homebattery/simulator.py` | Battery model, hourly simulation, bill (no selling by default; surplus solar is curtailed) | |
| `homebattery/forecasting.py` | `persistence` ("tomorrow = today"), `forecast_matrix`, random forest / XGBoost load forecasts per home (`ml_forecast_matrix`, `test_mae`) or pooled over the other homes (`pooled_forecast_matrix`) | weather features, solar forecast (Step 2) |
| `homebattery/controllers.py` | `rule_based`, `BatteryLP` / `plan` (battery LP), `perfect_foresight`, `mpc` | RL policy (Step 3), degradation cost (Step 4) |
| `homebattery/metrics.py` | bill, savings, self-consumption, MAE, RMSE | new metrics |
| `tests/` | simulator tests | a test for each new function |
| `scripts/data_prep/` | how `data-v2` was built from `data/raw/` | |

Interfaces: a **controller** is `f(t, soc, data) -> u` (battery power in kW; + charge, − discharge), and a
**forecaster** is `f(series, t, horizon=24) -> next 24 values`. Keep exploration notebooks in `notebooks/` and
outputs in `results/` (create them as needed; `results/` is not committed).

Default sizes and parameters: see [`docs/project_plan.md`](docs/project_plan.md#default-parameters).

## 4. Work together

1. Pull the latest `main`: `git pull`
2. Make a branch for your task: `git switch -c step1-mpc` (e.g. `step1-forecast`, `step3-rl`)
3. Commit small, clear changes; run `python -m pytest -q` before pushing
4. Push and open a pull request into `main`: `git push -u origin step1-mpc`
5. One teammate reviews, then merge. `main` should always run.

Rules: do not commit data or large outputs (`data/` and `results/` are ignored). If the data change, upload a new
release (`data-v2`, ...) and update `scripts/download_data.sh`.

## Team

Department of Civil and Environmental Engineering, University of California, Berkeley

- Jaden (Changyeob) Lee (corresponding) · changyeob.lee@berkeley.edu
- Aashonee Ashish Shah · aashonee_shah@berkeley.edu
- Sunghyun Kim · sunghyun.kim@berkeley.edu
- Yoonsung Chung · yoonsung_chung@berkeley.edu
