# Step 3 (RL): handoff notes

Status on Dec 2, 2026: the RL environment and training script work and are tested, but no RL agent beats the
simple rule yet. MPC with the same information beats the rule by $36 a year on the test homes. This note is the
starting point for the next round.

## 1. Set up

```bash
git switch step3-rl && git pull
pip install -r requirements.txt            # adds gymnasium and stable-baselines3; keep numpy 1.26
python -m pytest -q                        # 13 tests
```

The RL environment reads the cached load forecasts in `results/forecasts/` (not in Git). Either copy that folder
from Jaden, or build it once with `python scripts/mpc_grid.py 5kW-A` (about 30 minutes, memory-heavy).

## 2. Files

| File | What it does |
|---|---|
| `homebattery/rl_env.py` | `HomeYear` (one home's year: data, forecasts, prices as known at each hour) and `BatteryEnv` (Gymnasium environment, one hour per step) |
| `scripts/train_rl.py` | `python scripts/train_rl.py ppo\|dqn [steps]`: trains on 20 homes, tests on 10 held-out homes against the rule, MPC and perfect foresight |
| `homebattery/controllers.py` | `rule_based`, `tou_rule` (time-of-use rule), `mpc`, `perfect_foresight`, `known_prices` (4 PM price rule shared by MPC and RL) |
| `scripts/mpc_grid.py` | MPC and both rules for 30 homes and 4 price cases; caches the load forecasts |
| `docs/project_plan.md` | "Step 3 MDP" table: state, action, reward, episodes, algorithm, split |

Outputs go to `results/rl/` (not in Git): the model, normalization stats, `<algo>_test_bills.csv` and the training
curve `<algo>_monitor_<i>.monitor.csv` (bill of every 168 h training episode = minus column `r`).

## 3. Setup of the experiment

- Case A: 5 kW solar, 10 kWh / 5 kW battery, selling at Flex × NBT/E-ELEC ratio. This is where MPC clearly beats
  the rules, so it is where RL has something to win.
- Same information as MPC: next 24 h prices (tomorrow's from 4 PM), pooled RF load forecast, "tomorrow = today"
  solar forecast. Within each hour the battery covers the forecast error, as MPC does.
- Train on 20 homes (random home, start day and SoC, 168 h episodes, truncated), test on 10 held-out homes
  (every third home) for a full year.
- `BatteryEnv` options: `levels` (None = continuous for PPO, n = discrete for DQN), `relative_to_rule`
  (action 0 = the rule-based controller), `action_kw` (power of action ±1).

## 4. Results so far (10 held-out homes, median $/year saved vs. the rule-based controller)

| Version | Settings | PPO | DQN |
|---|---|---|---|
| v1 | action 0 = idle battery, ±5 kW, 1 M steps | −38 (−35 with smaller initial noise) | −55 (11 levels) |
| v2 | action 0 = the rule, ±5 kW, 1 M steps | −44 | −34 (11 levels) |
| v3 (current defaults) | action 0 = the rule, ±2 kW, PPO lr 1e-4 / n_steps 2048 / batch 512, DQN 5 levels, 3 M steps | −80 | −57 |
| MPC (reference) | pooled RF load, persistence solar | +36 | |
| Perfect foresight | | +53 | |

Earlier runs are kept in `results/rl/ppo_v1`, `ppo_v2`, `ppo_v3`, `dqn_v1`, `dqn_v2` on Jaden's machine.

## 5. What we see

- Training does not improve: the weekly bill in training stays around $4.7-5.5 for 3 M steps, while the rule gets
  $2.87 on the same kind of episodes.
- PPO and DQN make the same mistake: they deviate from the rule towards "use the battery less, buy instead", at all
  hours including the night (PPO +0.7 kW on average). Keeping energy overnight is useless because the sun refills
  the battery the next day.
- The gain available over the rule is small: about $1.2 a week. Exploration noise costs more than that, so the
  learning signal is weak.

Because both algorithms are wrong in the same direction, a setup problem is possible. Suspects:
1. Truncated 168 h episodes: the value of the energy left in the battery at the cut may be learned wrongly.
2. With selling on, charging is capped at surplus solar, so positive actions often have no effect. The policy can
   drift positive without feedback in those hours.
3. Reward scale: hourly costs are a few cents; check `VecNormalize` reward normalization.

## 6. Suggested next steps (in this order)

1. Sanity check on the easiest version: one home, actual load and solar instead of forecasts (pass the actual
   values into `HomeYear.Lf` / `Sf`), no selling or case A. Can PPO beat the rule on its own training home? If not,
   it is a setup bug; if yes, the difficulty is the forecasts and generalization.
2. Watch the actions while training (mean deviation by hour, as in section 5) rather than only the final bill.
3. Try longer episodes (e.g. 720 h) or no truncation for evaluation-like training.
4. Try SAC (off-policy, continuous) with the same environment: one line in `make_model`.
5. If time runs out: report RL as a negative result. With the same information, RL did not beat the rule because
   the extra gain (~$1.2 a week) is smaller than the cost of exploration, while MPC captures it directly with a
   model of the battery and the bill.

## 7. Other results to keep in mind (30 homes, median $/year vs. the rule-based controller)

| Price case | Time-of-use rule | MPC (realistic) | Perfect foresight |
|---|---|---|---|
| 5 kW, no selling (Flex) | −2 | −23 | +9 |
| 3 kW, no selling | +1 | −2 | +34 |
| Case A: Flex + selling | −1 | +37 | +63 |
| Case B: E-ELEC + NBT (today's solar tariff) | +151 | +126 | +208 |

MPC is worth it when prices change every day and selling is allowed (case A); with fixed daily price patterns
(case B) the time-of-use rule does as well or better.
