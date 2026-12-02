"""
Step 3: train an RL battery controller on 20 homes and compare it with the rule and MPC on the 10 held-out homes.

Algorithms: PPO (on-policy, continuous action) and DQN (off-policy, Q-learning with a neural network, 11 power
levels). Case: 5 kW solar, 10 kWh / 5 kW battery, selling case A (Flex x NBT/E-ELEC ratio). Load forecast: pooled
random forest (needs results/forecasts/ from scripts/mpc_grid.py); solar forecast: "tomorrow = today". MPC gets the
same forecasts and price information. Held-out homes: every third home in sorted order.
The action is relative to the rule (BatteryEnv(relative_to_rule=True)): action 0 behaves like the rule-based
controller; trained from an idle-battery reference, PPO and DQN still lost to the rule after 1 M steps.

Output: results/rl/<algo>_5kW-A.zip (+ normalization stats), results/rl/<algo>_test_bills.csv and the
training curve results/rl/<algo>_monitor_<i>.monitor.csv (bill of each 168 h training episode).
Run from the repository root:  python scripts/train_rl.py ppo|dqn [timesteps]   (default 3,000,000)
"""
from pathlib import Path
import sys
import pandas as pd
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from homebattery import data, metrics, simulator  # noqa: E402
from homebattery.controllers import mpc, perfect_foresight, rule_based  # noqa: E402
from homebattery.rl_env import BatteryEnv, HomeYear, year_bill  # noqa: E402

CASE = dict(pv_kw=5.0, export="scaled", tariff="flex")
OUT = ROOT / "results" / "rl"
N_ENVS = 8
LEVELS = {"ppo": None, "dqn": 5}                     # DQN: -2, -1, 0, +1, +2 kW around the rule
RELATIVE = True
ACTION_KW = 2.0                                      # deviations from the rule of up to 2 kW


def make_model(algo, env):
    if algo == "ppo":
        return PPO("MlpPolicy", env, gamma=0.99, n_steps=2048, batch_size=512, learning_rate=1e-4, seed=0,
                   policy_kwargs=dict(log_std_init=-1.0))   # exploration noise std 0.37 x 2 kW
    return DQN("MlpPolicy", env, gamma=0.99, buffer_size=500_000, learning_starts=50_000, batch_size=256,
               train_freq=4, target_update_interval=5_000, exploration_fraction=0.1, exploration_final_eps=0.02,
               learning_rate=1e-4, seed=0)


if __name__ == "__main__":
    algo = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3_000_000
    homes = data.home_ids()
    test = homes[::3]
    train = [h for h in homes if h not in test]
    OUT.mkdir(parents=True, exist_ok=True)

    years = [HomeYear(h, **CASE) for h in train]
    env = VecNormalize(DummyVecEnv([lambda i=i: Monitor(BatteryEnv(years, seed=i, levels=LEVELS[algo],
                                                                   relative_to_rule=RELATIVE, action_kw=ACTION_KW),
                                                        str(OUT / f"{algo}_monitor_{i}"))
                                    for i in range(N_ENVS)]), gamma=0.99)
    model = make_model(algo, env)
    model.learn(total_timesteps=steps)
    model.save(OUT / f"{algo}_5kW-A")
    env.save(OUT / f"{algo}_5kW-A_vecnormalize.pkl")

    test_years = [HomeYear(h, **CASE) for h in test]
    eval_env = BatteryEnv(test_years, evaluate=True, levels=LEVELS[algo], relative_to_rule=RELATIVE, action_kw=ACTION_KW)
    policy = lambda obs: model.predict(env.normalize_obs(obs), deterministic=True)[0]
    b, rows = simulator.Battery(), []
    for i, (home, y) in enumerate(zip(test, test_years)):
        bill = lambda controller: metrics.bill(simulator.simulate(controller, y.d, b))
        rows.append(dict(bldg_id=home, no_battery=metrics.bill(simulator.no_battery(y.d)), rule=bill(rule_based),
                         mpc=bill(mpc(b, y.Lf, y.Sf)), rl=year_bill(policy, eval_env, i),
                         perfect=bill(perfect_foresight(y.d, b))))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{algo}_test_bills.csv", index=False, float_format="%.2f")
    for c in ["mpc", "rl", "perfect"]:
        df[f"{c}_vs_rule"] = df["rule"] - df[c]
    print(f"\n{algo}: median over held-out homes ($/year saved vs. the rule)")
    print(df[["mpc_vs_rule", "rl_vs_rule", "perfect_vs_rule"]].median().round(1).to_string())
    print("homes where RL beats MPC:", int((df["rl"] < df["mpc"]).sum()), "of", len(df))
