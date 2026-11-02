"""
Export credit prices (Net Billing Tariff) for the optional export extension.

Under the Net Billing Tariff (Solar Billing Plan), exported solar earns an Energy Export Credit (EEC) that varies by
month, weekday vs weekend/holiday and hour (576 values). PG&E publishes one price sheet per interconnection
application year; this uses the 2026 sheet (the 2025 sheet has the same values).

Input (data/raw/pge_eec/, from https://www.pge.com/assets/pge/docs/vanities/PGE-EEC-Price-Sheets.zip):
    PGE_Solar Billing Plan_EEC Values Price Sheet 2026.pdf
    Layout: weekday table first, then weekend/holiday table; 24 rows (12 AM .. 11 PM) x 12 months
    (January .. December) x (Produced, Delivered). Hours are local clock time (daylight saving applied).

Output:
    data/main_2018/price_pge_export_on_2018_calendar.csv
    export_price_usd_kwh = Produced + Delivered credit. The ACC Plus bonus (about $0.009/kWh for 2026
    applicants, 9 years) is not included.

Run from the repository root:  python scripts/data_prep/4_build_export_prices.py   (needs pypdf)
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, USLaborDay, USMemorialDay,
                                    USPresidentsDay, USThanksgivingDay, nearest_workday)
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/pge_eec"
MAIN = ROOT / "data/main_2018"
VINTAGE = 2026
HOURS_2018 = pd.date_range("2018-01-01 00:00", "2018-12-31 23:00", freq="h")


class PGEHolidays(AbstractHolidayCalendar):
    """Holidays PG&E treats like weekends for time-of-use pricing."""
    rules = [Holiday("New Year", month=1, day=1, observance=nearest_workday), USPresidentsDay, USMemorialDay,
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay,
             Holiday("Veterans Day", month=11, day=11, observance=nearest_workday), USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


# 1) Read the two tables: rows with 24 numbers = 12 months x (Produced, Delivered).
text = PdfReader(RAW / f"PGE_Solar Billing Plan_EEC Values Price Sheet {VINTAGE}.pdf").pages[0].extract_text()
rows = [re.findall(r"\$(\d\.\d{5})", line) for line in text.splitlines()]
rows = np.array([[float(x) for x in r] for r in rows if len(r) == 24])
assert rows.shape == (48, 24), rows.shape
produced = rows[:, 0::2].reshape(2, 24, 12)    # [weekday/weekend, hour, month]
delivered = rows[:, 1::2].reshape(2, 24, 12)

# Spot checks against the sheet: September weekday 7 PM, August weekend 7 PM, April weekend 3 PM.
assert produced[0, 19, 8] == 0.59312 and produced[1, 19, 7] == 0.96585 and produced[1, 15, 3] == 0.0

# 2) Map onto 2018 hours. Our hours are PST; the sheet uses local clock time, so convert first.
local = HOURS_2018.tz_localize("Etc/GMT+8").tz_convert("America/Los_Angeles")
holidays = PGEHolidays().holidays("2018-01-01", "2018-12-31")
weekend = ((local.dayofweek >= 5) | local.normalize().tz_localize(None).isin(holidays)).astype(int)
h, m = local.hour, local.month - 1
out = pd.DataFrame({
    "hour_start_pst": HOURS_2018,
    "weekend_or_holiday": weekend,
    "export_produced_usd_kwh": produced[weekend, h, m],
    "export_delivered_usd_kwh": delivered[weekend, h, m],
})
out["export_price_usd_kwh"] = out["export_produced_usd_kwh"] + out["export_delivered_usd_kwh"]
out.to_csv(MAIN / "price_pge_export_on_2018_calendar.csv", index=False, float_format="%.5f")
print(f"export prices ({VINTAGE} sheet): {len(out)} hours, mean {out.export_price_usd_kwh.mean():.4f}, "
      f"max {out.export_price_usd_kwh.max():.3f} $/kWh, {int(weekend.sum() / 24)} weekend/holiday days")
