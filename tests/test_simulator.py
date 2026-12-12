import numpy as np
import pandas as pd
import pytest

from homebattery.simulator import Battery, simulate, no_battery
from homebattery import metrics
from homebattery.controllers import rule_based, perfect_foresight, mpc
from homebattery.forecasting import persistence, forecast_matrix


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


def test_perfect_foresight_is_best_and_ends_at_start_soc():
    data, b = toy(), Battery(soc0_kwh=0.0)    # start empty so the rule cannot win by draining the initial charge
    sim = simulate(perfect_foresight(data, b), data, b)
    assert metrics.bill(sim) <= metrics.bill(simulate(rule_based, data, b)) + 1e-6
    assert sim.attrs["final_soc"] == pytest.approx(b.soc0_kwh, abs=1e-4)
    data["p_exp"] = 0.05                                               # also solves with selling
    assert metrics.bill(simulate(perfect_foresight(data, b), data, b)) < metrics.bill(sim)


def test_mpc_runs_and_is_close_to_perfect_foresight_with_actual_values():
    data, b = toy(96), Battery()
    best = metrics.bill(simulate(perfect_foresight(data, b), data, b))
    assert metrics.bill(simulate(mpc(b), data, b)) <= best + 0.05
    Lf, Sf = forecast_matrix(persistence, data["L"]), forecast_matrix(persistence, data["S"])
    assert Lf.shape == (96, 24)
    assert metrics.bill(simulate(mpc(b, Lf, Sf), data, b)) < metrics.bill(no_battery(data))
    data["p_exp"] = 0.05
    simulate(mpc(b, Lf, Sf), data, b)                                  # also runs with selling


def test_mpc_does_not_see_prices_before_4pm(monkeypatch):
    from homebattery import controllers
    planned = []
    solve = controllers.BatteryLP.solve
    monkeypatch.setattr(controllers.BatteryLP, "solve",
                        lambda self, L, S, p, *a: planned.append(np.array(p)) or solve(self, L, S, p, *a))
    data, b = toy(72), Battery()
    data.iloc[48:, data.columns.get_loc("p")] = 9.0                     # day 3 prices, posted at 4 PM on day 2
    mpc(b)(39, 5.0, data)                                               # 3 PM: not posted yet
    mpc(b)(40, 5.0, data)                                               # 4 PM: posted
    mpc(b, prices_known_from=None)(39, 5.0, data)                       # all prices known
    assert planned[0].max() < 9.0 and planned[1].max() == 9.0 and planned[2].max() == 9.0


def test_ml_features_use_only_past_load():
    from homebattery.forecasting import _features, FEATURES
    idx = pd.date_range("2018-01-01", periods=400, freq="h")
    load = pd.Series(np.random.default_rng(0).random(400), index=idx)
    t = 300
    before = _features(load).query("origin == @t")[FEATURES]
    changed = load.copy()
    changed.iloc[t:] += 10.0                                           # change the load from hour t on
    after = _features(changed).query("origin == @t")[FEATURES]
    pd.testing.assert_frame_equal(before, after)                       # forecasts made at t cannot see it


def test_pooled_forecast_scales_to_the_home():
    from homebattery.forecasting import pooled_forecast_matrix
    idx = pd.date_range("2018-01-01", periods=24 * 60, freq="h")
    shape = 1 + 0.5 * np.sin(2 * np.pi * idx.hour / 24)
    others = [pd.Series(k * shape, index=idx) for k in (1.0, 2.0)]
    M = pooled_forecast_matrix(pd.Series(5.0 * shape, index=idx), others)   # a home 5x larger than any seen
    assert M.shape == (len(idx), 24)
    truth = np.array([5.0 * shape[min(t + k, len(idx) - 1)] for t in range(168, len(idx)) for k in range(24)])
    assert np.mean(np.abs(M[168:].ravel() - truth)) < 0.05 * truth.mean()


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


def test_solar_features_use_only_past_data():
    from homebattery.forecasting import _solar_features, SOLAR_FEATURES
    idx = pd.date_range("2018-01-01", periods=400, freq="h")
    rng = np.random.default_rng(0)
    actual = pd.Series(rng.random(400), index=idx)
    fc1_pv = pd.Series(rng.random(400), index=idx)
    fc1_cloud = pd.Series(rng.random(400) * 100, index=idx)
    t = 300

    before = _solar_features(actual, fc1_pv, fc1_cloud).query("origin == @t")[SOLAR_FEATURES]
    changed = actual.copy()
    changed.iloc[t:] += 10.0                                           # change the actual solar from hour t
    after = _solar_features(changed, fc1_pv, fc1_cloud).query("origin == @t")[SOLAR_FEATURES]
    pd.testing.assert_frame_equal(before, after)                       # forecasts made at t cannot see it

def test_rl_env_bill_matches_simulator():
    rl_env = pytest.importorskip("homebattery.rl_env")
    from homebattery import data as data_mod
    try:
        home = data_mod.home_ids()[0]
        y = rl_env.HomeYear(home)                                        # case A, pooled load forecast
    except FileNotFoundError:
        pytest.skip("data or results/forecasts/ (scripts/mpc_grid.py) not available")
    for levels in (None, 11):
        env = rl_env.BatteryEnv([y], evaluate=True, levels=levels)
        idle = (lambda obs: 5) if levels else (lambda obs: np.zeros(1))  # planned power 0 kW
        rl_bill = rl_env.year_bill(idle, env, 0)
        # same thing in the simulator: the battery only covers the forecast error of each hour
        ctrl = lambda t, soc, d: (y.S[t] - y.L[t]) - (y.Sf[t, 0] - y.Lf[t, 0])
        assert rl_bill == pytest.approx(metrics.bill(simulate(ctrl, y.d, Battery())), rel=1e-9)
        assert env.observation_space.shape == (104,)


def test_rl_action_zero_relative_to_rule_is_the_rule():
    rl_env = pytest.importorskip("homebattery.rl_env")
    from homebattery import data as data_mod
    try:
        y = rl_env.HomeYear(data_mod.home_ids()[0])
    except FileNotFoundError:
        pytest.skip("data or results/forecasts/ (scripts/mpc_grid.py) not available")
    env = rl_env.BatteryEnv([y], evaluate=True, relative_to_rule=True)
    rl_bill = rl_env.year_bill(lambda obs: np.zeros(1), env, 0)
    assert rl_bill == pytest.approx(metrics.bill(simulate(rule_based, y.d, Battery())), rel=1e-9)
