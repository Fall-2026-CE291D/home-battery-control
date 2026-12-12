"""Battery controllers. Interface: controller(t, soc, data) -> requested battery power u (kW; + charge, - discharge).

To add: RL policy (Step 3). Formulation: README.md.
"""
import cvxpy as cp
import numpy as np

END_PENALTY = 10.0   # $/kWh for ending a plan below the required SoC; far above any price, so binding only if needed


def rule_based(t, soc, data):
    """Baseline: charge with surplus solar, otherwise discharge to cover the shortfall."""
    return data["S"].iat[t] - data["L"].iat[t]


PEAK = (16, 21)   # E-ELEC peak, 4-9 PM local time; the Flex price is usually highest then too


def tou_rule(t, soc, data):
    """Baseline that knows the daily price pattern but uses no forecasts or optimization.

    7 AM-4 PM: charge with surplus solar, never discharge (keep the energy for the peak).
    4-9 PM peak: cover the shortfall; in hours when selling pays at least the buy price (NBT on late-summer
    evenings), also sell the stored energy evenly over the remaining peak hours. Otherwise stored energy is worth more
    for the home's own use, since selling it cheap means buying it back later.
    Night (9 PM-7 AM): cover the shortfall from the battery.
    """
    hour = data.index[t].tz_localize("Etc/GMT+8").tz_convert("America/Los_Angeles").hour   # index is PST
    net = data["S"].iat[t] - data["L"].iat[t]
    if 7 <= hour < PEAK[0]:
        return max(net, 0.0)
    if PEAK[0] <= hour < PEAK[1] and "p_exp" in data and data["p_exp"].iat[t] >= data["p"].iat[t]:
        return -max(-net, soc / (PEAK[1] - hour))                  # the simulator caps it at what the battery holds
    return net


class BatteryLP:
    """Cheapest battery schedule over T hours, as an LP. Built once, then re-solved with new numbers (fast for MPC).

    min  sum p*G - p_exp*E
    s.t. SoC(t+1) = SoC(t) + eta*c - d/eta,  0 <= SoC <= capacity,  0 <= c, d <= power
         G - E + S - X + d = L + c,  G, E >= 0,  0 <= X <= S (curtailed solar)
         SoC(T) >= soc_end (if given; soft, $10/kWh penalty on any shortfall so the LP is always feasible)
    Without export, E = 0 (no selling). With export, charging is limited to surplus solar (no grid energy resold),
    matching simulator.simulate. In hours where p_exp > p the LP would buy and sell at once (unbounded), so it
    values exports at min(p_exp, p) there; the simulator still credits the full p_exp, so with exports the
    plan is near-optimal rather than exact.
    """

    def __init__(self, T, battery, export=False, fixed_end=True):
        b = battery
        self.L, self.S, self.surplus = (cp.Parameter(T, nonneg=True) for _ in range(3))
        self.p, self.p_exp = cp.Parameter(T), cp.Parameter(T)
        self.soc0, self.soc_end = cp.Parameter(), cp.Parameter()
        c, d, G, X = (cp.Variable(T, nonneg=True) for _ in range(4))
        short = cp.Variable(nonneg=True)                    # end-of-horizon SoC shortfall
        self.soc = cp.Variable(T + 1)
        cons = [self.soc[0] == self.soc0, self.soc[1:] == self.soc[:-1] + b.eta * c - d / b.eta,
                self.soc >= 0, self.soc <= b.capacity_kwh, c <= b.power_kw, d <= b.power_kw, X <= self.S]
        if fixed_end:
            cons.append(self.soc[T] + short >= self.soc_end)
        if export:
            E = cp.Variable(T, nonneg=True)
            cons += [G - E + self.S - X + d == self.L + c, c <= self.surplus]
            cost = self.p @ G - self.p_exp @ E
        else:
            cons.append(G + self.S - X + d == self.L + c)
            cost = self.p @ G
        self.export, self.fixed_end = export, fixed_end
        self.ignore_dpp = T > 168     # compiling for fast re-solves only pays off for short MPC horizons
        self.problem = cp.Problem(cp.Minimize(cost + END_PENALTY * short), cons)

    def solve(self, L, S, p, soc0, soc_end=None, p_exp=None) -> np.ndarray:
        """Returns the planned SoC (T + 1 values)."""
        L, S = np.maximum(np.asarray(L, dtype=float), 0.0), np.maximum(np.asarray(S, dtype=float), 0.0)
        self.L.value, self.S.value, self.p.value = L, S, np.asarray(p, dtype=float)
        self.soc0.value = soc0
        self.soc_end.value = soc0 if soc_end is None else soc_end
        if self.export:
            self.p_exp.value = np.minimum(np.asarray(p_exp, dtype=float), self.p.value)
            self.surplus.value = np.maximum(S - L, 0.0)
        self.problem.solve(solver=cp.HIGHS, ignore_dpp=self.ignore_dpp)
        if self.problem.status != cp.OPTIMAL:
            raise RuntimeError(f"battery LP not solved: {self.problem.status}")
        return self.soc.value


def plan(L, S, p, battery, soc0, soc_end=None, p_exp=None) -> np.ndarray:
    """Solve one battery LP over len(L) hours (see BatteryLP). Returns the planned SoC (len(L) + 1 values)."""
    lp = BatteryLP(len(L), battery, export=p_exp is not None, fixed_end=soc_end is not None)
    return lp.solve(L, S, p, soc0, soc_end, p_exp)


def follow(soc_target, battery):
    """Controller that steers the battery to soc_target[t+1] each hour (one planned SoC path)."""
    def controller(t, soc, data):
        delta = soc_target[t + 1] - soc
        return delta / battery.eta if delta > 0 else delta * battery.eta
    return controller


def perfect_foresight(data, battery):
    """Upper bound: the whole year solved as one LP with actual load, solar and prices (final SoC = start SoC).
    Returns a controller for simulator.simulate; no real controller can beat its bill."""
    p_exp = data["p_exp"] if "p_exp" in data else None
    target = plan(data["L"], data["S"], data["p"], battery, battery.soc0_kwh, battery.soc0_kwh, p_exp)
    return follow(target, battery)


def window(x, t, horizon=24):
    """x[t : t+horizon], repeating the last hour near the end of the year."""
    return np.asarray(x)[np.minimum(np.arange(t, t + horizon), len(x) - 1)]


def known_prices(x, index, t, horizon=24, known_from=16):
    """Prices for hours t .. t+horizon-1 as known at hour t. PG&E posts tomorrow's Flex prices at 4 PM
    (known_from=16); before that, tomorrow's hours use today's price at the same hour. known_from=None: all known."""
    p = window(x, t, horizon)
    hour = index[t].hour
    if known_from is not None and hour < known_from:
        tomorrow = np.arange(horizon) >= 24 - hour                   # plan hours past midnight
        p = np.where(tomorrow, window(x, max(t - 24, 0), horizon), p)
    return p


def mpc(battery, load_forecast=None, solar_forecast=None, horizon=24, correct=True, prices_known_from=16):
    """Model predictive control: every hour, plan the next `horizon` hours as an LP and apply the first hour.

    load_forecast / solar_forecast: arrays of shape (hours, horizon); row t = forecast made at hour t for hours
    t .. t+horizon-1 (see forecasting.forecast_matrix). None = actual values (perfect forecasts).
    Prices: see known_prices (tomorrow's Flex prices from 4 PM). Export credits that follow the Flex price
    (data.attrs["export"] == "scaled", case A) are known at the same time; the NBT credit is a published table, so
    its actual values are used. Each plan must end at the
    battery's starting SoC, so the controller cannot gain by emptying the battery at the end of every horizon.
    correct=True: within the hour, the battery also covers the forecast error of the current hour (actual minus
    forecast surplus), like a home inverter holding grid import at the planned level. The rule-based controller
    uses the same real-time information. correct=False applies the planned power as is.
    """
    lp = None

    def controller(t, soc, data):
        nonlocal lp
        export = "p_exp" in data
        if lp is None:
            lp = BatteryLP(horizon, battery, export=export)
        L = window(data["L"], t, horizon) if load_forecast is None else load_forecast[t]
        S = window(data["S"], t, horizon) if solar_forecast is None else solar_forecast[t]
        p = known_prices(data["p"], data.index, t, horizon, prices_known_from)
        p_exp = None
        if export:
            follows_flex = data.attrs.get("export") == "scaled"
            p_exp = known_prices(data["p_exp"], data.index, t, horizon, prices_known_from if follows_flex else None)
        target = lp.solve(L, S, p, soc, battery.soc0_kwh, p_exp)
        delta = target[1] - soc
        u = delta / battery.eta if delta > 0 else delta * battery.eta
        if correct:
            u += (data["S"].iat[t] - data["L"].iat[t]) - (S[0] - L[0])
        return u

    return controller
