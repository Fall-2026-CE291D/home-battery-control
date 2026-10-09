# Machine-Learning Forecasts and Predictive Control for Minimizing the Electricity Bill of a Home Solar-Battery System under Hourly Prices

Fall 2026 · CE291D (UC Berkeley) semester project

A single-family, four-person home in Alameda County, California, installs rooftop solar and a battery and buys
electricity at PG&E's Hourly Flex Pricing. Every hour, a controller decides how much to charge or discharge the
battery so that the annual bill is as low as possible. Prices are known a day ahead, but tomorrow's household
demand and solar output are not, so the project combines **machine learning (forecasting)** with **control
(deciding battery actions)**.

**Research question:** when do better forecasts and smarter control meaningfully increase savings?

![Project framework](docs/framework.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh          # data from the data-v1 release (see below)
python -m pytest -q                    # run from the repository root
```

**Getting the data.** Data are not stored in git; they are in the
[`data-v1` release](https://github.com/Fall-2026-CE291D/home-battery-control/releases/tag/data-v1).
You need access to this repository (ask Jaden for an invite).

- **With the GitHub CLI:** install it once (`brew install gh` on macOS, or [cli.github.com](https://cli.github.com)),
  log in once with `gh auth login` (GitHub.com → HTTPS → web browser), then run `bash scripts/download_data.sh`.
  Add `--raw` to also get `data/raw/` (original downloads, only needed to rebuild the data).
- **By hand:** download `data-v1-main.zip` from the release page and unzip it into `data/`.

Check: `data/main_2018/` contains six `.csv` files.

## Plan

| Step | What | Data |
|---|---|---|
| **1** | ML load forecasting + model predictive control (MPC), one home. Cases: no battery · rule-based · MPC with persistence / random forest / XGBoost forecasts · perfect-foresight LP (upper bound) | D1, D2, D4 |
| **2** | Weather-informed forecasting of load and solar; forecast error vs cost; ablation; solar and battery sizing | D1-D4 |
| **3** | Reinforcement learning controller (PPO or DQN), trained on 30 homes, compared with MPC | D1-D4 |
| **4** | Battery degradation cost κ·Σ(c(t)+d(t)) added to the objective | D1-D4 |

Details: [`docs/project_plan.md`](docs/project_plan.md)

### Control problem (hourly, t = 1 h)

| | |
|---|---|
| State | battery state of charge SoC(t) (kWh) |
| Input | charging power c(t) ≥ 0, discharging power d(t) ≥ 0 (kW) |
| Disturbances (forecast) | household load L(t), solar output S(t) |
| Dynamics | SoC(t+1) = SoC(t) + η·c(t) − d(t)/η |
| Energy balance | G(t) + S(t) + d(t) = L(t) + c(t) + X(t); grid import G(t) ≥ 0, curtailed solar X(t) ≥ 0 (no selling to the grid) |
| Constraints | 0 ≤ SoC ≤ capacity; c, d ≤ max power; final SoC = initial SoC |
| Objective | minimize Σ p(t)·G(t), p(t) = hourly price ($/kWh) |

Baseline sizes (varied in Step 2): 5 kW solar, 10 kWh / 5 kW battery, 90% one-way efficiency.

## Data

| ID | Dataset | Source | Period | File (in `data/main_2018/`) |
|---|---|---|---|---|
| D1 | Hourly load, 30 simulated single-family 4-person homes, Alameda County | NREL ResStock 2024.2, AMY2018 | 2018 | `load_pv_hourly_2018.csv`, `homes_2018.csv` |
| D2 | Actual weather + PV output per kW computed from irradiance | Open-Meteo historical (Oakland) | 2018 | `weather_actual_2018.csv` |
| D3 | Day-ahead weather forecasts (1 and 2 days ahead) | Open-Meteo Previous Runs; 2018 = 2018 weather + real 2024-26 forecast errors | 2018 (synthetic), 2024-26 (real) | `weather_forecast_2018_synthetic.csv` |
| D4 | Hourly electricity price | PG&E Hourly Flex Pricing, E-ELEC rate, weekdays aligned to 2018 | 2024-26 | `price_pge_flex_on_2018_calendar.csv` |

All time columns are `hour_start_pst` (Pacific Standard Time, start of the hour). Columns, sources and
limitations: [`data/README.md`](data/README.md).

## Repository layout

```
├── homebattery/             # shared code
│   ├── data.py              # load a home's load, weather, prices → scenario(bldg_id, pv_kw)
│   ├── simulator.py         # battery model, hourly simulation, bill
│   ├── controllers.py       # rule-based (add MPC, perfect foresight, RL policy here)
│   ├── forecasting.py       # persistence (add random forest, XGBoost here)
│   └── metrics.py           # bill, savings, self-consumption, MAE, RMSE
├── tests/
├── scripts/
│   ├── download_data.sh
│   └── data_prep/           # how data-v1 was built from data/raw/
├── docs/                    # project plan, framework figure
└── data/                    # not in git; see data/README.md
```

```python
from homebattery import data, simulator, metrics
from homebattery.controllers import rule_based

d = data.scenario(data.home_ids()[0], pv_kw=5)            # columns L, S, p
base = simulator.no_battery(d)
run = simulator.simulate(rule_based, d, simulator.Battery())
print(metrics.bill(base), metrics.bill(run), metrics.savings(run, base))
```

## Workflow

- `main` stays runnable. Work on a branch (`step1-mpc`, `step2-forecast`, ...) and open a pull request; one
  teammate reviews before merging.
- Do not commit data or large outputs (`data/` and `results/` are ignored). New data go into a new release (`data-v2`).
- Run `python -m pytest -q` before pushing.

## Milestones (CE291D)

| Due | Deliverable |
|---|---|
| 2026-10-11 | Project proposal (2 pages) |
| 2026-11-08 | Midterm update (3 pages) |
| 2026-12-06 | Presentation slides |
| 2026-12-13 | Final report (10 pages) |

## Team

Department of Civil and Environmental Engineering, University of California, Berkeley

- Jaden (Changyeob) Lee (corresponding) · changyeob.lee@berkeley.edu
- Aashonee Ashish Shah · aashonee_shah@berkeley.edu
- Sunghyun Kim · sunghyun.kim@berkeley.edu
- Yoonsung Chung · yoonsung_chung@berkeley.edu
