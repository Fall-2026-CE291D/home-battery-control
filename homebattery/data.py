"""Load the project data (see data/README.md). All frames are indexed by hour_start_pst."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
MAIN = DATA / "main_2018"


def _read(name: str) -> pd.DataFrame:
    path = MAIN / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: bash scripts/download_data.sh")
    return pd.read_csv(path, parse_dates=["hour_start_pst"]).set_index("hour_start_pst")


def home_ids() -> list[int]:
    path = MAIN / "homes_2018.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: bash scripts/download_data.sh")
    return sorted(pd.read_csv(path)["bldg_id"].tolist())


def load(bldg_id: int) -> pd.Series:
    """Hourly total household use (kWh) of one home."""
    df = _read("load_pv_hourly_2018.csv")
    return df.loc[df["bldg_id"] == bldg_id, "load_kwh"].rename("load_kwh")


def weather_actual() -> pd.DataFrame:
    return _read("weather_actual_2018.csv")


def weather_forecast() -> pd.DataFrame:
    return _read("weather_forecast_2018_synthetic.csv")


def price_flex() -> pd.Series:
    """Hourly PG&E Flex price ($/kWh) on the 2018 calendar."""
    return _read("price_pge_flex_on_2018_calendar.csv")["flex_price_usd_kwh"]


def price_export() -> pd.Series:
    """Hourly export credit ($/kWh) under the Net Billing Tariff on the 2018 calendar (export extension)."""
    return _read("price_pge_export_on_2018_calendar.csv")["export_price_usd_kwh"]


# Transmission charge on E-ELEC (transmission + adjustments, $/kWh). PG&E adds it to the
# Flex price on bills but leaves it out of the published price. Source: E-ELEC tariff, Mar 2026.
TRANSMISSION_USD_KWH = 0.04638 + 0.00453


# E-ELEC time-of-use prices ($/kWh, all charges incl. transmission; every day of the week, local clock time).
# Summer = June-September. Peak 4-9 PM, part-peak 3-4 PM and 9 PM-12 AM, off-peak otherwise.
# Source: PG&E E-ELEC tariff sheet (docs/project_plan.md). The daily base services charge is left out (no battery
# can change it).
EELEC_USD_KWH = {("summer", "peak"): 0.55214, ("summer", "part_peak"): 0.39026, ("summer", "off_peak"): 0.33358,
                 ("winter", "peak"): 0.32063, ("winter", "part_peak"): 0.29854, ("winter", "off_peak"): 0.28468}


def eelec_period(index: pd.DatetimeIndex) -> pd.DataFrame:
    """E-ELEC season and time-of-use period of each hour (index in PST, periods in local clock time)."""
    local = index.tz_localize("Etc/GMT+8").tz_convert("America/Los_Angeles")
    hour = local.hour
    period = np.where((hour >= 16) & (hour < 21), "peak",
                      np.where((hour == 15) | (hour >= 21), "part_peak", "off_peak"))
    season = np.where((local.month >= 6) & (local.month <= 9), "summer", "winter")
    return pd.DataFrame({"season": season, "period": period}, index=index)


def price_eelec() -> pd.Series:
    """Hourly E-ELEC time-of-use price ($/kWh) on the 2018 calendar (case B: today's solar tariff)."""
    tou = eelec_period(price_export().index)
    return pd.Series([EELEC_USD_KWH[k] for k in zip(tou["season"], tou["period"])], index=tou.index,
                     name="eelec_price_usd_kwh")


def export_ratio() -> pd.Series:
    """Mean NBT export credit / E-ELEC price for each (season, period): what selling is worth relative to buying."""
    nbt = price_export()
    tou = eelec_period(nbt.index)
    mean_credit = nbt.groupby([tou["season"], tou["period"]]).mean()
    return (mean_credit / [EELEC_USD_KWH[k] for k in mean_credit.index]).rename("ratio")


def scenario(bldg_id: int, pv_kw: float = 5.0, transmission: float = TRANSMISSION_USD_KWH,
             export=False, tariff: str = "flex") -> pd.DataFrame:
    """One home's hourly inputs: load L, solar S (= pv_kw x PV per kW), price p.

    tariff="flex": p = Flex + transmission (main). tariff="eelec": p = E-ELEC time-of-use (case B).
    export adds p_exp (export credit), which lets the simulator sell surplus solar (see docs/project_plan.md):
      False   no selling (default)
      "scaled" / True   p x NBT/E-ELEC ratio for the hour's season and period (case A with tariff="flex")
      "nbt"   the NBT credit as published (case B with tariff="eelec"; with Flex it is the mixed pair)
    """
    S = pv_kw * weather_actual()["om_pv_est_kwh_per_kw"]
    p = price_flex() + transmission if tariff == "flex" else price_eelec()
    d = pd.DataFrame({"L": load(bldg_id), "S": S, "p": p})
    if export is True or export == "scaled":
        tou = eelec_period(d.index)
        ratio = export_ratio()
        d["p_exp"] = d["p"] * [ratio[k] for k in zip(tou["season"], tou["period"])]
    elif export == "nbt":
        d["p_exp"] = price_export()
    elif export:
        raise ValueError(export)
    d = d.dropna()
    d.attrs["export"] = "scaled" if export is True else export      # controllers: does p_exp follow the Flex price?
    return d
