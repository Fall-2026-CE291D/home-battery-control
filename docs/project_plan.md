# Project Plan

A home with new solar (5 kW) and a battery (10 kWh / 5 kW) buys electricity at PG&E Flex hourly prices. Every hour, a
controller decides how much to charge or discharge the battery to minimize the annual bill. The battery charges
from surplus solar or the grid; selling to the grid is not allowed (surplus solar with a full battery is curtailed).

**Research question:** when do better forecasts and smarter control meaningfully increase savings?

## Steps

| Step | Goal | Main tasks | Data |
|---|---|---|---|
| **1** ML load forecasting + MPC | Does MPC with ML forecasts beat simple rules, and how close is it to the best possible? | Random forest (main) and XGBoost (comparison) load forecasts; MPC (24 h LP, apply first hour); compare with no battery, rule-based, "tomorrow = today" forecast, perfect-foresight LP | D1, D2, D4 |
| **2** Weather-informed forecasting | When does forecast quality matter for cost? | Add weather forecasts and a solar forecast; forecast error vs cost; ablation over input groups; sizing (solar 3/5/8 kW × battery 5/10/15 kWh) | D1-D4 |
| **3** Reinforcement learning | Can a learned controller match MPC? | Simulator as RL environment (reward: −cost); PPO or DQN trained on 30 homes, tested on held-out homes/periods; compare with MPC given the same forecasts: cost (vs perfect foresight), results by season, robustness to forecast error (added noise), training and decision time, amount of training data | D1-D4 |
| **4** Battery degradation *(optional)* | How does wear cost change the strategy? | Add κ·Σ(c+d) to the objective at several κ; compare cycling and net savings | D1-D4 |

**Scope (after proposal feedback):** Steps 1-3 are the core; Step 4 is optional, so the MPC vs RL comparison in
Step 3 gets enough depth.

Steps 1-2 use one representative home. D1 load, D2 actual weather and solar, D3 weather forecasts, D4 Flex price
(see [`data/README.md`](../data/README.md)).

## Notes for implementation

- Forecast models: features = hour, weekday, month, holiday, lagged load (1 h, 24 h, 168 h); Step 2 adds `fc1_*`
  forecasts. Split by time (e.g. Jan-Aug train, Sep-Oct validation, Nov-Dec test).
- LPs (MPC, perfect foresight): the final-SoC rule below keeps savings from coming from emptying the battery.
- Metrics: annual bill, savings %, grid import, solar self-consumption, battery throughput; forecasts by MAE / RMSE.

### Step 3 MDP (`homebattery/rl_env.py`)

The RL agent gets exactly the information MPC gets, so the comparison is about the controller, not the inputs.
Status and results so far: [`docs/rl_handoff.md`](rl_handoff.md).

| | Definition |
|---|---|
| State | SoC / capacity; hour (sin, cos), weekend, day of year (sin, cos); next 24 h of buy and sell prices as known at that hour (tomorrow's from 4 PM); next 24 h of load forecast (pooled RF, ÷ home's Jan-Aug mean) and solar forecast (÷ panel kW); last hour's load and solar. 104 numbers |
| Action | battery power (+ charge, − discharge). Current default: a deviation of up to ±2 kW from the rule-based controller (action 0 = the rule); first tried: [−1, 1] × 5 kW with action 0 = idle battery. Continuous (PPO) or 5 levels (DQN). Within the hour the battery also covers the current hour's forecast error, as MPC does; the simulator enforces SoC and power limits and, with selling, solar-only charging |
| Transition | the simulator: SoC(t+1) = SoC(t) + 0.9 c − d / 0.9; load, solar and prices from the data. Load and solar are only forecast, so it is partially observed (as for MPC) |
| Reward | − hourly bill ($) = − (p G − p_exp E) |
| Episodes | training: random training home, start day and SoC, 168 h, truncated (value bootstrapped, so no reason to empty the battery at the end); evaluation: a full year from 5 kWh |
| Discount | γ = 0.99 (about 100 h ahead) |
| Algorithm | PPO (on-policy, continuous action, stable with little tuning; the simulator is fast, so on-policy sample use is affordable) and DQN (off-policy: Q-learning with a neural network, discrete action), both from stable-baselines3. SAC as a comparison if time allows |
| Split | 20 homes train, 10 held-out homes test (every third home); case: 5 kW, selling case A |

## Default parameters

Baseline case; change them in code when you vary sizes in Step 2.

| Parameter | Default | Where |
|---|---|---|
| Solar size | 5 kW (Step 2: 3 / 5 / 8) | `data.scenario(..., pv_kw=5)` |
| Battery capacity / power | 10 kWh / 5 kW (Step 2: 5 / 10 / 15 kWh) | `simulator.Battery(capacity_kwh=10, power_kw=5)` |
| Efficiency | 0.9 each way (charging and discharging) | `Battery(eta=0.9)` |
| Starting state of charge | 5 kWh | `Battery(soc0_kwh=5)` |
| Time step / MPC horizon | 1 hour / 24 hours | |
| Selling to the grid | not allowed (surplus solar is curtailed); extension: case A (`export="scaled"`) | `data.scenario(..., export=False)` |
| Price | Flex + transmission $0.051/kWh | `data.scenario(..., transmission=0.051)` |
| Price information | tomorrow's prices known from 4 PM (PG&E posts them then); before that, MPC uses today's price at the same hour | `mpc(..., prices_known_from=16)` |
| End-of-horizon rule | final SoC = starting SoC (add this to the MPC and perfect-foresight LPs) | |

## Optional extras

all 30 homes for Steps 1-2 · fixed time-of-use rate (E-ELEC) vs Flex ·
real-home check with Green Button data and `data/recent_2024_2026/` · 2-day-ahead planning (`fc2_*`).

### Extension: export credits (Net Billing Tariff)

**Status: later step, after Steps 1-3 (not for the midterm).** The data and simulator support are already in
`main` (merged early to avoid conflicts) but are off by default (`export=False`); whether to run this analysis is
still to be decided as a team. Question it would answer: does smarter control (MPC vs rule-based) matter more
when exports are allowed?

Under California's Net Billing Tariff, exports earn an hourly credit: small at midday, higher on late-summer
evenings. If time allows, allow exports:

- Split grid flow into import G⁺(t) ≥ 0 and export G⁻(t) ≥ 0 with L + c − S − d = G⁺ − G⁻.
- Objective: min Σ [p(t)·G⁺(t) − p_exp(t)·G⁻(t)]; still an LP. p_exp = 0 recovers the no-export baseline.
- Do not export grid-charged energy (e.g. G⁻ ≤ S + d and no grid charging for export), to avoid buy-and-resell.
- Data: `data.price_export()` (PG&E 2026 export credit price sheet on the 2018 calendar; mean about
  $0.10/kWh, up to $1.19 on August-September evenings). How the Flex pilot pays exports is not published.
- Simulator: done. `data.scenario(..., export="scaled")` (case A below) adds `p_exp`; the simulator then exports
  surplus (column `E`) and charges the battery from surplus solar only. LPs (MPC, perfect foresight): write them with G⁺ / G⁻ from the
  start so this is a parameter change.

**Which prices to pair (decided 2026-11-02).** Do not pair the Flex price with the NBT export credit as the main
case. The Flex price is a marginal price (mean about $0.11/kWh with transmission; the fixed subscription charge is
left out because the battery cannot change it), while NBT credits (mean about $0.10, up to $1.19) are designed
against full retail rates such as E-ELEC ($0.28-0.55/kWh). Mixed, exports beat imports in 655 hours a year (mostly
June-September, 4-10 PM), which no real tariff does; that alone makes up about 70% of the extra room for smarter
control with selling (median over 30 homes, 5 kW / 10 kWh: $341 per year mixed, $99 if exports are capped at the
import price, $9 with no selling).

Only two pairings exist in reality today, and neither has both hourly prices and selling:

| Real pairing | Buy | Sell |
|---|---|---|
| A home with solar today | E-ELEC time-of-use (fixed by season and period) | NBT export credit |
| A Flex pilot home | Flex (hourly) | none: the pilot does not accept NEM/NBT solar customers and does not publish an export payment |

Our research question is about hourly prices, and without selling the rule-based controller is already within $9 of
the best possible (little to compare MPC and RL on). So the main case A is an assumption, hourly prices with
selling, priced to keep NBT's relation to buying; case B is the real solar tariff of today:

| Case | Buy | Sell | Question | Code |
|---|---|---|---|---|
| A. Flex, NBT-scaled (main) | Flex + transmission | buy price × NBT/E-ELEC ratio for the season and time-of-use period | hourly prices with selling allowed | `scenario(..., export="scaled")` |
| B. Today's solar tariff | E-ELEC time-of-use | NBT export credit (`data.price_export()`) | a real solar home today; NBT requires E-ELEC | `scenario(..., tariff="eelec", export="nbt")` |
| Mixed (sensitivity only) | Flex + transmission | NBT export credit | | `scenario(..., export="nbt")` |

Case A ratios (mean NBT credit / E-ELEC price, 2018 calendar, local time; `data.export_ratio()`):

| Season | Peak (4-9 PM) | Part-peak (3-4 PM, 9 PM-12 AM) | Off-peak |
|---|---|---|---|
| Summer (Jun-Sep) | 0.74 | 0.48 | 0.20 |
| Winter (Oct-May) | 0.24 | 0.24 | 0.22 |

This keeps the hourly variation of Flex and the NBT pattern (selling is worth much less than buying, except on
summer evenings), and selling never pays more than buying. Over the year NBT pays 30% of E-ELEC on average, 13% in
the hours when surplus solar is actually exported. Sensitivities: a constant ratio (Flex × 0.30) and the mixed pair
(Flex buy + NBT sell). Case B uses E-ELEC time-of-use prices on the 2018 calendar (`data.price_eelec()`, from the
E-ELEC tariff sheet) and is also the "fixed time-of-use rate vs Flex" extra above. Even under B, NBT pays more than
E-ELEC in 216 hours a year (mostly August-September evenings).

