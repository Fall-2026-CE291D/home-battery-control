from pathlib import Path
import sys
import numpy as np
from stable_baselines3.common.monitor import Monitor
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from homebattery import data, simulator, metrics                                   # noqa: E402
from homebattery.controllers import window, rule_based, perfect_foresight    # noqa: E402
from homebattery.rl_env import BatteryEnv, HomeYear, year_bill               # noqa: E402
from stable_baselines3 import SAC                                            # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize       # noqa: E402

REL = True 

b = simulator.Battery()

#print(len(list((ROOT / "results" / "forecasts").glob("*.npz"))), (ROOT / "results" / "mpc_grid.csv").exists())
homes = data.home_ids()
test = homes[::3]
train = [h for h in homes if h not in test]

train_years = []
test_years = []

for train_home in train:
    y = HomeYear(train_home)
    train_years.append(y)
for test_home in test:
    y = HomeYear(test_home)
    test_years.append(y)

train_env = VecNormalize(DummyVecEnv([lambda: Monitor(BatteryEnv(train_years, seed=0, relative_to_rule=REL), str(ROOT / "results" / "sac_monitor"))]), gamma=0.99)
model = SAC("MlpPolicy", train_env, seed=0, ent_coef=0.08) #gamma is 0.99 by default, which is what we need for our purposes anyway. 
eval_env = BatteryEnv(test_years, battery=simulator.Battery(), episode_hours=168, evaluate=True, relative_to_rule=REL)
policy = lambda obs: model.predict(train_env.normalize_obs(obs), deterministic=True)[0]


all_bills = []
train_time = 0
eval_time = 0
for chunk in range(5): 
    rl_bill = []        
    t0 = time.perf_counter()                       
    model.learn(100_000, reset_num_timesteps=False)
    train_time += time.perf_counter() - t0
    for i in range(len(test_years)):
        t0 = time.perf_counter()
        rl_bill.append(year_bill(policy, eval_env, i))
        eval_time += time.perf_counter() - t0
    print((chunk + 1) * 100_000, "steps → RL bill", round(np.mean(rl_bill), 1))
    all_bills.append(rl_bill)
    np.save(ROOT / "results" / "sac_logged_full_bills.npy", np.array(all_bills))   # rows = chunks, columns = test homes in `test` order
    model.save(ROOT / "results" / f"sac_logged_full_{(chunk + 1) * 100}k")
    train_env.save(ROOT / "results" / f"vecnorm_logged_full_{(chunk + 1) * 100}k.pkl") 

print(f"Total training time: {train_time/60:.2f} minutes")
print(f"Total evaluation time: {eval_time/60:.2f} minutes")
print(f"Time per decision step: {eval_time / 438_000 * 1000: .2f} miliseconds")  # 438,000 = 5 chunks × 10 test homes × 168 hours per home x 52 weeks per year