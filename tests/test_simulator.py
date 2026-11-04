import numpy as np
import pandas as pd
import pytest

from homebattery.simulator import Battery, simulate, no_battery
from homebattery import metrics
from homebattery.controllers import rule_based


def toy(hours=48):
    t = np.arange(hours)
    S = np.clip(np.sin((t % 24 - 6) / 12 * np.pi), 0, None) * 4      # midday solar
    L = 0.6 + 0.8 * ((t % 24) >= 17)                                  # evening peak
    p = np.where((t % 24 >= 16) & (t % 24 < 21), 0.4, 0.1)            # expensive evening
    return pd.DataFrame({"L": L, "S": S, "p": p}, index=pd.date_range("2018-06-01", periods=hours, freq="h"))


def test_energy_balance_and_limits():
    data, b = toy(), Battery()
    sim = simulate(rule_based, data, b)
    lhs = sim["G"] + data["S"] + sim["d"]
    rhs = data["L"] + sim["c"] + sim["E"] + sim["X"]
    assert np.allclose(lhs, rhs)
    assert (sim["soc"] >= -1e-9).all() and (sim["soc"] <= b.capacity_kwh + 1e-9).all()
    assert (sim[["c", "d"]] <= b.power_kw + 1e-9).all().all()
    assert ((sim["c"] > 0) & (sim["d"] > 0)).sum() == 0


def test_battery_lowers_bill_on_toy_case():
    data = toy()
    assert metrics.bill(simulate(rule_based, data, Battery())) < metrics.bill(no_battery(data))


def test_export_credits_surplus_and_blocks_grid_charging():
    data = toy()
    data["p_exp"] = 0.05
    sim = simulate(lambda t, soc, d: 5.0, data, Battery())            # always ask to charge at full power
    assert (sim["X"] == 0).all() and sim["E"].sum() > 0
    assert (sim["c"] <= np.maximum(data["S"] - data["L"], 0) + 1e-9).all()   # charged from surplus solar only
    assert np.allclose(sim["cost"], data["p"] * sim["G"] - 0.05 * sim["E"])
    assert metrics.bill(no_battery(data)) < metrics.bill(no_battery(toy()))  # selling lowers the bill


def test_real_data_smoke():
    data_mod = pytest.importorskip("homebattery.data")
    try:
        ids = data_mod.home_ids()
    except FileNotFoundError:
        pytest.skip("data not downloaded")
    d = data_mod.scenario(ids[0], pv_kw=5.0)
    assert len(d) == 8760 and d.notna().all().all()


def test_export_price_cases():
    data_mod = pytest.importorskip("homebattery.data")
    try:
        ids = data_mod.home_ids()
    except FileNotFoundError:
        pytest.skip("data not downloaded")
    ratio = data_mod.export_ratio()
    assert ratio["summer", "peak"] == pytest.approx(0.74, abs=0.005)   # docs/project_plan.md, case A table
    a = data_mod.scenario(ids[0], export="scaled")                      # case A: Flex, NBT-scaled
    assert (a["p_exp"] <= a["p"]).all()                                 # selling never pays more than buying
    b = data_mod.scenario(ids[0], tariff="eelec", export="nbt")         # case B: E-ELEC + NBT
    assert b["p"].round(5).isin(list(data_mod.EELEC_USD_KWH.values())).all()
