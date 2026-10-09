# Project Plan: Steps 1 · 2 · 3 · 4

## One-line summary

**"If a 4-person single-family home without solar installs panels and a battery and uses PG&E's dynamic tariff (Hourly Flex Pricing), how should the battery be operated, and how much can it save?"**

```
① ML forecasts the future   →   ② Controller decides charge/discharge   →   ③ Evaluate with the electricity bill
   (load, solar)                   (every hour)                              (annual cost, savings)
```

## Common setup

| Element | Definition |
|---|---|
| State | Battery state of charge, SoC (kWh) |
| Control input | Charge / discharge each hour |
| Charging sources | ① surplus solar ② buying from the grid |
| Selling to the grid | **Not allowed** (surplus solar with a full battery is curtailed, no compensation). Optional extra. |
| Hourly balance | grid import + solar + discharge = load + charge + curtailed solar |
| Objective | Σ price(t) × grid import(t) |
| Constraints | 0 ≤ SoC ≤ capacity; charge, discharge ≤ max power; grid import ≥ 0; **final SoC = initial SoC** (prevents fake savings from emptying the battery at the end) |
| Defaults (example) | Solar 5 kW, battery 10 kWh / 5 kW, round-trip efficiency 90% |

**Code structure (split this way from the start)**
- **Simulator**: battery model, one-year hourly loop, cost and metrics (built in Step 1, reused to the end)
- **Forecaster**: returns the next 24 h of load (and later solar); swapped in each Step
- **Controller**: rule-based / MPC / RL; same inputs, returns charge/discharge

**MPC (Model Predictive Control):** every hour, forecast the next 24 h → solve the 24-h optimal plan (LP) → apply only the first hour → repeat (receding horizon).

**Metrics:** annual bill, savings %, grid import (kWh), peak grid import (kW), solar self-consumption %, curtailed solar (kWh), battery throughput (kWh)

---

## Step 1: ML forecast + MPC (submittable on its own)

**Data** (`data/main_2018/` (download with `scripts/download_data.sh`)): one representative home's load · solar = `om_pv_est_kwh_per_kw × 5 kW` (actual weather) · `price_pge_flex_on_2018_calendar.csv`

**ML (load forecasting, past data only, no weather)**
- Target: load for the next 24 hours
- Features: hour, weekday, month, holiday flag, lagged load (1 h, 24 h, 168 h ago, ...)
- Models, compared by MAE / RMSE:
  1. Persistence, "tomorrow = today" (baseline)
  2. **Random forest (main)**
  3. XGBoost (comparison: bagging vs boosting)
- Chronological split (e.g. Jan-Aug train, Sep-Oct validation, Nov-Dec test); fit preprocessing on training data only
- Solar in Step 1 uses persistence ("tomorrow = today"); solar forecasting comes in Step 2

**Control cases**

| # | Forecast | Controller |
|---|---|---|
| 1 | — | No battery (solar only) |
| 2 | — | Rule-based: charge from surplus solar, discharge when load > solar |
| 3 | Persistence | MPC |
| 4 | Random forest | MPC |
| 5 | XGBoost | MPC |
| 6 | Perfect foresight | Full-year LP (upper bound) |

**Deliverables:** metrics table for cases 1-6 · forecast error table · plot of a representative week (e.g. summer heat wave): SoC, price, load, solar · savings translated to a full-bill level using PG&E E-ELEC rates (team's tariff workbooks)

**What it shows:** how much MPC beats rules · whether better ML forecasts reduce cost · gap to perfect foresight = remaining value of forecasting

## Step 2: weather forecasts + solar forecasting

**Data:** `weather_forecast_2018_synthetic.csv` (forecast = input, actual = ground truth)

- Add forecast weather (temperature, humidity, cloud, irradiance) to the load models
- Add a solar forecast model: forecast irradiance / cloud / temperature → next-day PV
- Same models (random forest, XGBoost); LSTM if time allows
- New case: MPC + weather-aware ML forecasts

**Analyses**
- **Forecast error vs cost increase** — *when does forecasting matter for control?* (main contribution)
- **Ablation:** remove one input group at a time (calendar / lagged load / weather / irradiance) and compare forecast error and cost
- **Sizing:** solar 3/5/8 kW × battery 5/10/15 kWh
- Steps 1-2 use **one representative home**; running the other 29 homes is an optional generalization check

## Step 3: reinforcement learning

**Question:** can a model-free controller learned by trial and error match MPC?

- Environment = the Step 1 simulator (state: SoC, hour, recent load/solar, prices and forecasts for the next hours; action: charge/discharge; reward: −cost)
- Algorithms: PPO (continuous action) or DQN (discretized action)
- Train on many homes (the 30 homes; one home-year is too little data for RL), test on held-out homes / periods
- Compare with MPC (cases 4-5 and Step 2) and perfect foresight: cost, constraint handling, compute time at run time

## Step 4: battery degradation cost

**Question:** if every kWh cycled through the battery wears it out at a cost, how do the strategy and savings change?

- Add to the objective: degradation cost = rate ($/kWh) × (charge + discharge)
- Estimate the rate as battery price ÷ total lifetime energy throughput; test a few levels
- Re-run MPC (and RL if done) with and without degradation cost; compare battery throughput and number of cycles,
  net savings, and whether low-margin charge/discharge (small price differences) is skipped
- Shows quantitatively that ignoring degradation makes the battery cycle unrealistically often

## Optional extras (if time allows)

| Item | Question | Data |
|---|---|---|
| Selling to the grid | If surplus solar can be sold (export rate below purchase price, NEM 3.0), how do strategy and savings change? | Export rate only |
| Generalization (30 homes) | Do Step 1-2 results hold for the other 29 homes? | Available |
| Tariff comparison | Does a fixed TOU tariff (E-ELEC) change the value of the battery vs Flex? | Team's PG&E tariff workbooks (convert to hourly) |
| Real-home validation | Does it hold with a real home, real forecasts and real Flex prices? | Own Green Button data + `data/recent_2024_2026/` |
| Two-day-ahead planning | Does planning with 2-day forecasts help? | Available (`fc2_*`) |

---

```
Step 1  simulator + rules + MPC with RF / XGBoost load forecasts + upper bound   ← one home; minimum submittable result
Step 2  + weather forecasts + solar forecasting + error-vs-cost + ablation + sizing  ← one home
Step 3  + reinforcement learning vs MPC                                           ← trained on the 30 homes
Step 4  + battery degradation cost
Optional: selling, 30-home generalization, E-ELEC tariff comparison, real-home validation, 2-day-ahead planning
```

## Why each dataset is needed

| Data | Role | Needed? |
|---|---|---|
| Household load | Forecast target and "what actually happened" in the simulation | Required |
| PV output per kW | Builds the home with newly installed panels | Required |
| Open-Meteo actual weather | Ground truth, input to PV calculation | Required |
| Weather forecasts | A real controller only knows forecasts, not actual weather | Required (from Step 2) |
| PG&E Flex price | The cost the controller minimizes | Required |
| PG&E E-ELEC rates (team workbooks) | Full-bill level of savings; fixed-TOU comparison | Recommended |
| Home attributes | Interpreting results, choosing panel size | Nice to have |
| NREL existing PV (15 homes) | Reference to validate our PV calculation | Validation |
| NASA / NREL weather | Do conclusions hold with a different weather source? | Validation |
| CAISO price | Wholesale-price comparison | Optional |
