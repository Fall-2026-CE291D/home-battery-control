# Data

Data are not committed to git. Download them from the `data-v1` release:

```bash
bash scripts/download_data.sh          # data-v1-main.zip: main_2018/, recent_2024_2026/, checks/
bash scripts/download_data.sh --raw    # also data-v1-raw.zip: raw/
```

This creates the folders below. **Time convention:** every time column is `hour_start_pst`, the start of the hour
in Pacific Standard Time (UTC-8, no daylight saving). One row = one hour; 2018 has 8,760 hours.
Column prefixes: `om_` Open-Meteo actual weather · `fc1_` / `fc2_` forecast made 1 / 2 days earlier ·
`nrel_` NREL weather · `nasa_` NASA POWER weather.

## `main_2018/` (Steps 1-4)

| File | Contents |
|---|---|
| `load_pv_hourly_2018.csv` | 30 simulated single-family, 4-person homes in Alameda County. `bldg_id`, `load_kwh` (total household use), end uses (`cooling_kwh`, `heating_kwh`, `hot_water_kwh`, `plug_loads_kwh`). `has_pv`, `pv_kwh`, `net_load_kwh` are NREL's simulated existing PV for 15 homes and are **not** used in our scenario; `load_kwh` is total use regardless of PV. |
| `homes_2018.csv` | Home attributes (floor area, bedrooms, AC type, heating fuel, PV size, annual use). |
| `weather_actual_2018.csv` | Oakland weather from Open-Meteo, NREL and NASA POWER side by side. **`om_pv_est_kwh_per_kw`** = hourly PV output per 1 kW of panels (20° south-facing, temperature loss, 14 % other losses); multiply by system size. |
| `weather_forecast_2018_synthetic.csv` | 2018 forecasts: 2018 actual weather + the real forecast error of a random same-month day from 2024-26 (`error_source_date`, seed 42). `fc1_pv_est_kwh_per_kw` = PV from the forecast (model input); ground truth = `om_pv_est_kwh_per_kw`. |
| `price_pge_flex_on_2018_calendar.csv` | **Main tariff.** `flex_price_usd_kwh` = PG&E Hourly Flex price for that hour (generation `mec` + distribution `cld` + capacity `mgcc`). Prices from 2024-12-30 to 2025-12-29 shifted by 365 weeks so weekdays match 2018 (`source_hour_pst` = original date). |
| `price_caiso_on_2018_calendar.csv` | CAISO day-ahead wholesale price (PG&E load point), 2024 shifted onto 2018 (comparison only). |

Building net load for the Step 1 scenario:

```python
net_kwh = load_kwh - PV_KW * om_pv_est_kwh_per_kw   # e.g. PV_KW = 5
```

## `recent_2024_2026/` (real dates, for a real metered home)

| File | Period |
|---|---|
| `price_pge_flex_2024_2026.csv` | 2024-06-01 to 2026-10-07 (whole Flex history) |
| `price_caiso_2024_2025.csv` | 2024-01-01 to 2025-12-31 |
| `weather_actual_and_forecast_2024_2026.csv` | 2024-03-01 to 2026-10-07, actual weather + real 1- and 2-day-ahead forecasts |

## `checks/`

`weather_comparison.png` / `weather_comparison_summary.csv` (Open-Meteo vs NASA POWER against NREL weather; similar
accuracy) and `forecast_error_summary.csv` (1-day-ahead: temperature MAE about 1.4 °C, daily PV error about 10 %).

## `raw/`

Original downloads. `raw/nrel/CA_baseline_metadata_and_annual_results.parquet` lists all 57,394 simulated California
homes (to pick other homes); `raw/nrel/resstock_data_dictionary.tsv` explains NREL columns.
`raw/nrel/nrel_alameda_sf4person_hourly_2018.csv` uses **Eastern Standard Time** timestamps (per the NREL
README); the build script shifts them by −3 h.

## Sources

| Data | Source |
|---|---|
| Household load | NREL, [End-Use Load Profiles for the U.S. Building Stock](https://registry.opendata.aws/nrel-pds-building-stock/), ResStock 2024 release 2, AMY2018 (simulated homes run on actual 2018 weather); 15-minute data summed to hourly |
| Weather, forecasts | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) Historical Weather API (ERA5, ERA5-Land, ECMWF IFS) and Previous Runs API |
| Weather (comparison) | [NASA POWER](https://power.larc.nasa.gov/) hourly; NREL weather file for Alameda County (G0600010) |
| Price | [PG&E Hourly Flex Pricing](https://www.pge.com/en/account/rate-plans/current-hourly-flex-pricing.html), rate EELEC, circuit 013532223 (Bay Area, Diablo division), via the GridX pricing API used by PG&E's price page |
| Price (comparison) | CAISO OASIS `PRC_LMP`, day-ahead market, node `DLAP_PGAE-APND` |

## Limitations

1. Loads are simulated, not metered; individual homes are synthetic but calibrated at the stock level.
2. Prices come from 2024-26, not 2018 (CAISO keeps about 3 years; Flex started in June 2024). Weekdays match, holidays
   do not, and same-day links between heat waves and price spikes are lost.
3. Flex prices include only the dynamic generation and distribution charges; transmission and other charges are extra.
4. 2018 forecasts are synthetic (real forecast errors added to 2018 weather).
5. PV output comes from a simple model: correlation 0.98 with NREL's simulated PV, about 15 % more energy per year.

## Rebuild from `raw/`

```bash
python3 scripts/data_prep/1_build_dataset.py
python3 scripts/data_prep/2_build_forecasts.py
python3 scripts/data_prep/3_compare_weather.py
```
