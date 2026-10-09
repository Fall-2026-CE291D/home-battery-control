"""Hourly battery simulation and bill (no selling to the grid; surplus solar is curtailed).

Dynamics: SoC(t+1) = SoC(t) + eta*c(t) - d(t)/eta
Balance:  G(t) + S(t) + d(t) = L(t) + c(t) + X(t),  G >= 0 grid import, X >= 0 curtailed solar
Bill:     sum_t p(t) * G(t)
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
    `data` has columns L (load), S (solar), p (price) indexed by hour."""
    soc, rows = battery.soc0_kwh, []
    for t in range(len(data)):
        L, S, p = data["L"].iat[t], data["S"].iat[t], data["p"].iat[t]
        soc_new, c, d = step(battery, soc, controller(t, soc, data))
        net = L + c - S - d                      # > 0 buy from grid, < 0 surplus
        G, X = max(net, 0.0), max(-net, 0.0)     # surplus is curtailed (no selling)
        rows.append((soc, c, d, G, X, p * G))
        soc = soc_new
    out = pd.DataFrame(rows, index=data.index, columns=["soc", "c", "d", "G", "X", "cost"])
    out.attrs["final_soc"] = soc
    return out


def no_battery(data: pd.DataFrame) -> pd.DataFrame:
    return simulate(lambda t, soc, d: 0.0, data, Battery(capacity_kwh=0.0, soc0_kwh=0.0))
