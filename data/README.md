# Data

Not in git. Get it with `bash scripts/download_data.sh` (see the main README).
**You only need `main_2018/`.** One row = one hour; time column `hour_start_pst` = start of the hour in Pacific
Standard Time (UTC-8, no daylight saving).

## Why 2018

The household load (NREL) is simulated with actual 2018 weather, so everything is aligned to 2018 (8,760 hours).

| Data | Year used | Why |
|---|---|---|
| Household load | 2018 (real weather year) | NREL ResStock, simulated with 2018 weather |
| Actual weather, solar output | 2018 | Open-Meteo history; solar is calculated from it |
| Weather forecasts | 2018 weather + 2024-26 forecast errors | Open-Meteo's forecast archive starts in March 2024 |
| Electricity price | Dec 30, 2024 – Dec 29, 2025, shifted to 2018 (weekdays matched) | PG&E Flex prices start in June 2024 |

## `main_2018/`

| File | Key columns |
|---|---|
| `load_pv_hourly_2018.csv` | `bldg_id`, **`load_kwh`** (total use), end uses (`cooling_kwh`, `heating_kwh`, ...). Ignore `has_pv`, `pv_kwh`, `net_load_kwh` (NREL's existing PV, not our scenario) |
| `homes_2018.csv` | one row per home: floor area, bedrooms, AC, heating fuel, ... |
| `weather_actual_2018.csv` | `om_*` Open-Meteo weather; **`om_pv_est_kwh_per_kw`** = solar output per kW of panels (× system size) |
| `weather_forecast_2018_synthetic.csv` | `fc1_*` / `fc2_*` forecasts made 1 / 2 days ahead; `fc1_pv_est_kwh_per_kw` = forecast solar |
| `price_pge_flex_on_2018_calendar.csv` | **`flex_price_usd_kwh`** = hourly price; `source_hour_pst` = original date |
| `price_caiso_on_2018_calendar.csv` | wholesale price, comparison only |
| `price_pge_export_on_2018_calendar.csv` | **`export_price_usd_kwh`** = credit for exported solar (Net Billing Tariff, 2026 price sheet; export extension only, a later step after Steps 1-3) |

`homebattery.data.scenario(bldg_id, pv_kw)` already combines these into hourly load `L`, solar `S` and price `p`.

## Other folders

- `recent_2024_2026/`: prices and weather + real forecasts on their real dates (for an optional real-home check)
- `checks/`: data quality checks (weather sources agree; 1-day-ahead forecast error about 1.4 °C, daily solar about 10 %)
- `raw/`: original downloads (`--raw`); rebuild with `scripts/data_prep/`

## Limitations

1. Loads are simulated, not measured.
2. Prices are from a later year, so 2018 heat waves and price spikes don't line up day by day.
3. The published Flex price leaves out transmission; `scenario()` adds it ($0.051/kWh, E-ELEC tariff). The rest of
   the bill is a fixed subscription charge that the battery cannot change, so bills here are not full bills: report
   savings in dollars, not as a percent of the bill.
4. Solar is from a simple model (correlation 0.98 with NREL's simulated PV, about 15 % more energy per year).
5. Export credits are PG&E's 2026 price sheet (576 values: month x weekday/weekend x hour), not tied to a real date.
   Pairing them with Flex import prices is our assumption: the Flex pilot does not say how exports are paid.
   The "Produced" part is for PG&E generation customers; CCA customers (e.g. Ava in Alameda County) get their CCA's.

## Sources

NREL [End-Use Load Profiles](https://registry.opendata.aws/nrel-pds-building-stock/) (ResStock 2024.2, AMY2018) ·
[Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) historical weather and Previous Runs APIs ·
[PG&E Hourly Flex Pricing](https://www.pge.com/en/account/rate-plans/current-hourly-flex-pricing.html) (rate EELEC,
circuit 013532223) · [PG&E Solar Billing Plan](https://www.pge.com/en/clean-energy/solar/getting-started-with-solar/solar-billing-plan.html)
export credit price sheets · CAISO OASIS (`DLAP_PGAE-APND`) · [NASA POWER](https://power.larc.nasa.gov/) (comparison)
