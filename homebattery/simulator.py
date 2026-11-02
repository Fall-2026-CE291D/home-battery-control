"""Hourly battery simulation and bill.

Dynamics: SoC(t+1) = SoC(t) + eta*c(t) - d(t)/eta
Balance:  G(t) + S(t) + d(t) = L(t) + c(t) + E(t) + X(t),  G >= 0 grid import, E >= 0 export, X >= 0 curtailed solar
Bill:     sum_t p(t) * G(t) - p_exp(t) * E(t)

Default: no selling, so surplus solar is curtailed (E = 0). If `data` has a `p_exp` column (export credit, see
`data.scenario(..., export=True)`), surplus is exported instead, and the battery charges only from surplus solar so
that no grid energy is resold.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Battery:
    capacity_kwh: float = 10.0
    power_kw: float = 5.0
    eta: float = 0.9          # one-way efficiency
    soc0_kwh: float = 5.0     # initial (and required final) state of charge


def step(battery: Battery, soc: float, u: float) -> tuple[float, float, float]:
    """Apply a requested battery power u (kW for one hour; + charge, - discharge).
    Returns (new_soc, c, d) after power and capacity limits."""
    if u >= 0:
        c = min(u, battery.power_kw, (battery.capacity_kwh - soc) / battery.eta)
        return soc + battery.eta * c, c, 0.0
    d = min(-u, battery.power_kw, soc * battery.eta)
    return soc - d / battery.eta, 0.0, d


def simulate(controller, data: pd.DataFrame, battery: Battery) -> pd.DataFrame:
    """Run a controller hour by hour. `controller(t, soc, data)` returns requested power u (kW).
    `data` has columns L (load), S (solar), p (price) indexed by hour, and optionally p_exp (export credit)."""
    export = "p_exp" in data
    soc, rows = battery.soc0_kwh, []
    for t in range(len(data)):
        L, S, p = data["L"].iat[t], data["S"].iat[t], data["p"].iat[t]
        p_exp = data["p_exp"].iat[t] if export else 0.0
        u = controller(t, soc, data)
        if export:
            u = min(u, max(S - L, 0.0))          # charge from surplus solar only (no buy-and-resell)
        soc_new, c, d = step(battery, soc, u)
        net = L + c - S - d                      # > 0 buy from grid, < 0 surplus
        G, surplus = max(net, 0.0), max(-net, 0.0)
        E, X = (surplus, 0.0) if export else (0.0, surplus)
        rows.append((soc, c, d, G, E, X, p * G - p_exp * E))
        soc = soc_new
    out = pd.DataFrame(rows, index=data.index, columns=["soc", "c", "d", "G", "E", "X", "cost"])
    out.attrs["final_soc"] = soc
    return out


def no_battery(data: pd.DataFrame) -> pd.DataFrame:
    return simulate(lambda t, soc, d: 0.0, data, Battery(capacity_kwh=0.0, soc0_kwh=0.0))
