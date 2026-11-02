"""Battery controllers. Interface: controller(t, soc, data) -> requested battery power u (kW; + charge, - discharge).

To add: MPC (Steps 1-2), RL policy (Step 3). Formulation: README.md.
"""
import cvxpy as cp
import numpy as np


def rule_based(t, soc, data):
    """Baseline: charge with surplus solar, otherwise discharge to cover the shortfall."""
    return data["S"].iat[t] - data["L"].iat[t]


def plan(L, S, p, battery, soc0, soc_end=None, p_exp=None) -> np.ndarray:
    """Cheapest battery schedule over len(L) hours, as an LP. Returns the planned SoC (len(L) + 1 values).

    min  sum p*G - p_exp*E
    s.t. SoC(t+1) = SoC(t) + eta*c - d/eta,  0 <= SoC <= capacity,  0 <= c, d <= power
         G - E + S - X + d = L + c,  G, E >= 0,  0 <= X <= S (curtailed solar)
         SoC(end) = soc_end (if given)
    Without p_exp, E = 0 (no selling). With p_exp, charging is limited to surplus solar (no grid energy resold),
    matching simulator.simulate. In hours where p_exp > p the LP would buy and sell at once (unbounded), so it
    values exports at min(p_exp, p) there; the simulator still credits the full p_exp, so with exports the
    plan is near-optimal rather than exact. Reused by MPC with a 24 h horizon and forecasts instead of actual L, S.
    """
    L, S, p = (np.asarray(x, dtype=float) for x in (L, S, p))
    T, b = len(L), battery
    c, d, G, X = (cp.Variable(T, nonneg=True) for _ in range(4))
    soc = cp.Variable(T + 1)
    cons = [soc[0] == soc0, soc[1:] == soc[:-1] + b.eta * c - d / b.eta,
            soc >= 0, soc <= b.capacity_kwh, c <= b.power_kw, d <= b.power_kw, X <= S]
    if soc_end is not None:
        cons.append(soc[T] == soc_end)
    if p_exp is None:
        cons.append(G + S - X + d == L + c)
        cost = p @ G
    else:
        E = cp.Variable(T, nonneg=True)
        cons += [G - E + S - X + d == L + c, c <= np.maximum(S - L, 0.0)]
        cost = p @ G - np.minimum(np.asarray(p_exp, dtype=float), p) @ E
    prob = cp.Problem(cp.Minimize(cost), cons)
    prob.solve(solver=cp.HIGHS)
    if prob.status != cp.OPTIMAL:
        raise RuntimeError(f"battery LP not solved: {prob.status}")
    return soc.value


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
