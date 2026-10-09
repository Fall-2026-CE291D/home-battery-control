"""
Build clean, time-aligned hourly datasets for the battery-control project.

All outputs use one time convention:
    hour_start_pst = start of the hour, Pacific Standard Time (UTC-8, no daylight saving)

Inputs (data/raw/):
    nrel/nrel_alameda_sf4person_hourly_2018.csv  ResStock 2024.2 AMY2018, 30 homes, hourly
                                                 (NREL timestamps are EST -> shifted -3 h here)
    nrel/G0600010_2018.csv                       Weather NREL used for Alameda County (hour-ending, PST)
    weather/openmeteo_oakland_hourly_2018.csv    Open-Meteo archive, already hour-start PST
    weather/nasa_power_oakland_hourly_2018_utc_raw.csv  NASA POWER hourly (UTC, hour start)
    pge_flex/pge_flex_eelec_013532223_hourly.csv PG&E Hourly Flex Pricing (GridX API), local time with offset
    caiso/caiso_dam_lmp_dlap_pgae_2024_2025.csv  CAISO day-ahead LMP, PG&E DLAP, hourly

Outputs:
    data/main_2018/load_pv_hourly_2018.csv            per-home hourly load and PV (kWh)
    data/main_2018/homes_2018.csv                     metadata of the 30 homes
    data/main_2018/weather_actual_2018.csv            Open-Meteo + NASA + NREL weather, PV per kW
    data/main_2018/price_pge_flex_on_2018_calendar.csv  2025 Flex prices on the 2018 calendar
    data/main_2018/price_caiso_on_2018_calendar.csv     2024 CAISO prices on the 2018 calendar
    data/recent_2024_2026/price_pge_flex_2024_2026.csv  Flex prices as published
    data/recent_2024_2026/price_caiso_2024_2025.csv     CAISO prices as published

Run from the energy_project folder:  python3 scripts/data_prep/1_build_dataset.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
MAIN = ROOT / "data/main_2018"            # 2018 files used in Step 1-2
RECENT = ROOT / "data/recent_2024_2026"  # real-time-period files (prices as published)
for d in (MAIN, RECENT):
    d.mkdir(parents=True, exist_ok=True)
HOURS_2018 = pd.date_range("2018-01-01 00:00", "2018-12-31 23:00", freq="h")


def roll_to_2018(df, time_col):
    """After a fixed shift, a few hours fall outside 2018. Wrap them to the other
    end of the year so every series has exactly 8760 hours (documented in README)."""
    t = df[time_col]
    t = t.where(t >= HOURS_2018[0], t + pd.DateOffset(years=1))
    t = t.where(t <= HOURS_2018[-1], t - pd.DateOffset(years=1))
    df[time_col] = t
    return df


# 1) Loads + PV: EST -> PST is -3 hours
L = pd.read_csv(RAW / "nrel/nrel_alameda_sf4person_hourly_2018.csv",
                parse_dates=["hour_start_local_standard"])
L["hour_start_pst"] = L.pop("hour_start_local_standard") - pd.Timedelta(hours=3)
L = roll_to_2018(L, "hour_start_pst")
L["pv_kwh"] = -L["pv_kwh"]  # NREL stores generation as negative consumption; make it positive
L = L.rename(columns={"total_kwh": "load_kwh", "net_kwh": "net_load_kwh"})
cols = ["bldg_id", "has_pv", "hour_start_pst", "load_kwh", "pv_kwh", "net_load_kwh",
        "cooling_kwh", "heating_kwh", "hot_water_kwh", "plug_loads_kwh"]
L = L[cols].sort_values(["bldg_id", "hour_start_pst"])
assert L.groupby("bldg_id").size().eq(8760).all()
L.to_csv(MAIN / "load_pv_hourly_2018.csv", index=False, float_format="%.4f")

# 2) Weather
W = pd.read_csv(RAW / "weather/openmeteo_oakland_hourly_2018.csv", parse_dates=["hour_start_pst"])
W = W.drop(columns="time_stamp_utc").rename(columns={
    "temperature_2m": "om_temp_c", "relative_humidity_2m": "om_rh_pct", "dew_point_2m": "om_dewpoint_c",
    "precipitation": "om_precip_mm", "cloud_cover": "om_cloud_pct", "wind_speed_10m": "om_wind_ms",
    "shortwave_radiation": "om_ghi_wm2", "direct_normal_irradiance": "om_dni_wm2",
    "diffuse_radiation": "om_dhi_wm2", "global_tilted_irradiance": "om_poa_20deg_south_wm2"})
N = pd.read_csv(RAW / "nrel/G0600010_2018.csv", parse_dates=["date_time"])
N["hour_start_pst"] = N.pop("date_time") - pd.Timedelta(hours=1)  # hour-ending -> hour-start
N = N.rename(columns={
    "Dry Bulb Temperature [°C]": "nrel_temp_c", "Relative Humidity [%]": "nrel_rh_pct",
    "Wind Speed [m/s]": "nrel_wind_ms", "Wind Direction [Deg]": "nrel_wind_dir_deg",
    "Global Horizontal Radiation [W/m2]": "nrel_ghi_wm2",
    "Direct Normal Radiation [W/m2]": "nrel_dni_wm2", "Diffuse Horizontal Radiation [W/m2]": "nrel_dhi_wm2"})
WX = W.merge(N, on="hour_start_pst", how="left")

# NASA POWER (hourly, UTC; HR = hour start, values are hourly means). -999 = missing.
import io
txt = (RAW / "weather/nasa_power_oakland_hourly_2018_utc_raw.csv").read_text()
A = pd.read_csv(io.StringIO(txt.split("-END HEADER-")[1].strip())).replace(-999, float("nan"))
A["hour_start_pst"] = pd.to_datetime(dict(year=A.YEAR, month=A.MO, day=A.DY, hour=A.HR)) - pd.Timedelta(hours=8)
A = A.rename(columns={
    "T2M": "nasa_temp_c", "RH2M": "nasa_rh_pct", "T2MDEW": "nasa_dewpoint_c", "WS10M": "nasa_wind_ms",
    "PRECTOTCORR": "nasa_precip_mm", "ALLSKY_SFC_SW_DWN": "nasa_ghi_wm2", "ALLSKY_SFC_SW_DNI": "nasa_dni_wm2",
    "ALLSKY_SFC_SW_DIFF": "nasa_dhi_wm2", "CLRSKY_SFC_SW_DWN": "nasa_clearsky_ghi_wm2", "ALLSKY_KT": "nasa_clearness_index"})
A = A[[c for c in A.columns if c.startswith("nasa_")] + ["hour_start_pst"]]
WX = WX.merge(A, on="hour_start_pst", how="left")

# Simple PV estimate from Open-Meteo, per 1 kW of panels (kWh per hour).
# POA irradiance on a 20° south-facing panel, cell temperature from NOCT=45°C,
# -0.4 %/°C temperature loss, 14 % other system losses (inverter, wiring, soiling).
# Multiply by a system size in kW (e.g. 5) to get a home's PV output.
poa = WX["om_poa_20deg_south_wm2"]
t_cell = WX["om_temp_c"] + poa / 800 * (45 - 20)
WX["om_pv_est_kwh_per_kw"] = (poa / 1000 * (1 - 0.004 * (t_cell - 25)) * 0.86).clip(lower=0)
assert len(WX) == 8760
WX.to_csv(MAIN / "weather_actual_2018.csv", index=False)

# 3) CAISO prices
P = pd.read_csv(RAW / "caiso/caiso_dam_lmp_dlap_pgae_2024_2025.csv")
P["hour_start_pst"] = (pd.to_datetime(P["INTERVALSTARTTIME_GMT"], utc=True)
                       - pd.Timedelta(hours=8)).dt.tz_localize(None)
P = (P.pivot_table(index="hour_start_pst", columns="LMP_TYPE", values="MW", aggfunc="mean")
       .rename(columns=str.lower).add_prefix("price_").add_suffix("_usd_mwh").reset_index())
P["price_lmp_usd_kwh"] = P["price_lmp_usd_mwh"] / 1000
P.to_csv(RECENT / "price_caiso_2024_2025.csv", index=False, float_format="%.5f")

# 4) Put 2024 prices on the 2018 calendar.
# 2018-01-01 and 2024-01-01 are both Mondays, 313 weeks apart, so adding 313 weeks keeps
# the weekday; after Feb 2024 the calendar date is one day earlier (leap day). Good enough
# for seasonal + weekday patterns; holidays are not matched exactly.
m = pd.DataFrame({"hour_start_pst": HOURS_2018})
m["source_hour_pst"] = m["hour_start_pst"] + pd.Timedelta(weeks=313)
m = m.merge(P.rename(columns={"hour_start_pst": "source_hour_pst"}), on="source_hour_pst", how="left")
num = m.columns.drop(["hour_start_pst", "source_hour_pst"])
m[num] = m[num].interpolate(limit=3)  # fill rare single-hour gaps
m.to_csv(MAIN / "price_caiso_on_2018_calendar.csv", index=False, float_format="%.5f")

# 4b) PG&E Hourly Flex Pricing (rate EELEC, circuit 013532223), USD/kWh.
# Timestamps carry their UTC offset (-0700 summer / -0800 winter) -> convert to PST.
F = pd.read_csv(RAW / "pge_flex/pge_flex_eelec_013532223_hourly.csv")
F["hour_start_pst"] = (pd.to_datetime(F["start_time_local"], utc=True)
                       - pd.Timedelta(hours=8)).dt.tz_localize(None)
F = F.drop(columns="start_time_local").drop_duplicates("hour_start_pst").sort_values("hour_start_pst")
F = F[["hour_start_pst", "flex_price_usd_kwh", "flex_generation_mec_usd_kwh",
       "flex_distribution_cld_usd_kwh", "flex_generation_mgcc_usd_kwh", "price_status"]]
F.to_csv(RECENT / "price_pge_flex_2024_2026.csv", index=False, float_format="%.6f")

# Same trick for 2018: 2018-01-01 + 365 weeks = 2024-12-30 (also a Monday), so the 2018 year
# maps onto 2024-12-30 .. 2025-12-29 of Flex prices with matching weekdays.
f = pd.DataFrame({"hour_start_pst": HOURS_2018})
f["source_hour_pst"] = f["hour_start_pst"] + pd.Timedelta(weeks=365)
f = f.merge(F.drop(columns="price_status").rename(columns={"hour_start_pst": "source_hour_pst"}),
            on="source_hour_pst", how="left")
num = f.columns.drop(["hour_start_pst", "source_hour_pst"])
f[num] = f[num].interpolate(limit=3)
f.to_csv(MAIN / "price_pge_flex_on_2018_calendar.csv", index=False, float_format="%.6f")
print("flex hours", len(F), F.hour_start_pst.min(), "->", F.hour_start_pst.max(),
      "| flex mapped missing", int(f["flex_price_usd_kwh"].isna().sum()))

# 5) Home metadata
H = pd.read_csv(RAW / "nrel/nrel_alameda_sf4person_metadata.csv")
H = H[H["selected_in_hourly_file"] == 1].drop(columns="selected_in_hourly_file")
H.to_csv(MAIN / "homes_2018.csv", index=False)

print("load rows", len(L), "| homes", L.bldg_id.nunique(),
      "| weather rows", len(WX), "| price hours", len(P),
      "| mapped price missing", int(m["price_lmp_usd_mwh"].isna().sum()))
