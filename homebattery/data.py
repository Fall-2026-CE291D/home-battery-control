"""Load the project data (see data/README.md). All frames are indexed by hour_start_pst."""
from pathlib import Path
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


def scenario(bldg_id: int, pv_kw: float = 5.0, transmission: float = TRANSMISSION_USD_KWH,
             export: bool = False) -> pd.DataFrame:
    """One home's hourly inputs: load L, solar S (= pv_kw x PV per kW), price p (Flex + transmission).
    export=True adds p_exp (export credit), which lets the simulator sell surplus solar."""
    S = pv_kw * weather_actual()["om_pv_est_kwh_per_kw"]
    d = pd.DataFrame({"L": load(bldg_id), "S": S, "p": price_flex() + transmission})
    if export:
        d["p_exp"] = price_export()
    return d.dropna()
