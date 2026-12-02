"""Reinforcement-learning environment (Step 3): the simulator, one hour per step, in the Gymnasium interface.

MDP (docs/project_plan.md):
  state   battery SoC; hour, weekend, day of year; the next 24 h of buy and sell prices as known to the controller
          (tomorrow's from 4 PM, as in mpc); the next 24 h of load and solar forecasts; last hour's load and solar.
          Load is divided by the home's Jan-Aug mean and solar by the panel size, so one policy fits every home.
  action  battery power in [-1, 1] x power_kw (+ charge, - discharge): continuous (PPO), or one of `levels` evenly
          spaced values (DQN; 11 levels = 1 kW steps). Within the hour the battery also covers the forecast error
          of the current hour, exactly as mpc(correct=True) does, so both get the same information.
          relative_to_rule=True: the action is added to the forecast surplus (solar - load), so action 0 behaves
          exactly like the rule-based controller and the agent learns when to deviate from it. Same information,
          same battery limits; only the reference point of the action changes.
  reward  - (hourly bill), in dollars
  episode training: a random training home, start day and SoC, `episode_hours` long (truncated, not terminated,
          so the agent has no reason to empty the battery at the end). Evaluation: a whole year from soc0.
Same battery model, selling rule and bill as simulator.simulate.
"""
from pathlib import Path
import gymnasium as gym
import numpy as np

from homebattery import data, forecasting as fc, simulator
from homebattery.controllers import known_prices

FORECASTS = Path(__file__).resolve().parents[1] / "results" / "forecasts"   # written by scripts/mpc_grid.py
H = 24


class HomeYear:
    """One home's year for one case: actual inputs, forecasts and scales, ready for fast stepping."""

    def __init__(self, home, pv_kw=5.0, export="scaled", tariff="flex", load_forecast="pooled"):
        d = data.scenario(home, pv_kw=pv_kw, export=export, tariff=tariff)
        self.d, self.pv_kw, self.T = d, pv_kw, len(d)
        self.L, self.S, self.p = (d[c].to_numpy() for c in ("L", "S", "p"))
        self.p_exp = d["p_exp"].to_numpy() if "p_exp" in d else np.zeros(self.T)
        self.export = "p_exp" in d
        self.Lf = np.load(FORECASTS / f"{home}.npz")[load_forecast]
        self.Sf = fc.forecast_matrix(fc.persistence, self.S)
        self.scale = d["L"][d.index.month <= 8].mean()
        hours = np.arange(self.T)
        self.time = np.stack([np.sin(2 * np.pi * d.index.hour / 24), np.cos(2 * np.pi * d.index.hour / 24),
                              (d.index.dayofweek >= 5).astype(float),
                              np.sin(2 * np.pi * hours / self.T), np.cos(2 * np.pi * hours / self.T)], axis=1)
        exp_known_from = 16 if d.attrs.get("export") == "scaled" else None   # as in mpc()
        self.prices = np.stack([np.concatenate([known_prices(d["p"], d.index, t),
                                                known_prices(d["p_exp"], d.index, t, known_from=exp_known_from)
                                                if self.export else np.zeros(H)])
                                for t in range(self.T)])

    def obs(self, t, soc, battery):
        last = max(t - 1, 0)
        return np.concatenate([[soc / battery.capacity_kwh], self.time[t], self.prices[t],
                               self.Lf[t] / self.scale, self.Sf[t] / self.pv_kw,
                               [self.L[last] / self.scale, self.S[last] / self.pv_kw]]).astype(np.float32)


class BatteryEnv(gym.Env):
    """`years`: list of HomeYear (built once and shared by parallel environments). `levels`: None = continuous
    action, else the number of discrete power levels."""

    def __init__(self, years, battery=None, episode_hours=168, evaluate=False, seed=None, levels=None,
                 relative_to_rule=False, action_kw=None):
        """action_kw: power of action +-1 (default: the battery's power); smaller values make finer actions."""
        self.years, self.relative_to_rule = years, relative_to_rule
        self.action_kw = action_kw
        self.battery = battery or simulator.Battery()
        self.episode_hours, self.evaluate = episode_hours, evaluate
        n = len(self.years[0].obs(0, 0.0, self.battery))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        if levels:
            self.power_levels = np.linspace(-1.0, 1.0, levels)
            self.action_space = gym.spaces.Discrete(levels)
        else:
            self.power_levels = None
            self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.home = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        b = self.battery
        if self.evaluate:                                     # whole year of home `options["home"]` from soc0
            self.y = self.years[(options or {}).get("home", 0)]
            self.t, self.end, self.soc = 0, self.y.T, b.soc0_kwh
        else:
            self.y = self.years[self.rng.integers(len(self.years))]
            self.t = int(self.rng.integers(0, self.y.T - self.episode_hours))
            self.end, self.soc = self.t + self.episode_hours, float(self.rng.uniform(0, b.capacity_kwh))
        return self.y.obs(self.t, self.soc, b), {}

    def step(self, action):
        y, t, b = self.y, self.t, self.battery
        level = self.power_levels[int(action)] if self.power_levels is not None else float(np.clip(action[0], -1, 1))
        u = level * (self.action_kw or b.power_kw)
        if self.relative_to_rule:
            u += y.Sf[t, 0] - y.Lf[t, 0]                        # action 0 = the rule on the forecast surplus
        u += (y.S[t] - y.L[t]) - (y.Sf[t, 0] - y.Lf[t, 0])     # cover this hour's forecast error, as mpc does
        if y.export:
            u = min(u, max(y.S[t] - y.L[t], 0.0))               # charge from surplus solar only
        self.soc, c, d = simulator.step(b, self.soc, u)
        net = y.L[t] + c - y.S[t] - d
        G, surplus = max(net, 0.0), max(-net, 0.0)
        E = surplus if y.export else 0.0
        cost = y.p[t] * G - y.p_exp[t] * E
        self.t += 1
        truncated = self.t >= self.end
        obs = y.obs(min(self.t, y.T - 1), self.soc, b)
        return obs, -cost, False, truncated, {"cost": cost}


def year_bill(policy, env, home_index):
    """Annual bill of `policy(obs) -> action` on one evaluation home (env built with evaluate=True)."""
    obs, _ = env.reset(options={"home": home_index})
    total, done = 0.0, False
    while not done:
        obs, _, _, done, info = env.step(policy(obs))
        total += info["cost"]
    return total
