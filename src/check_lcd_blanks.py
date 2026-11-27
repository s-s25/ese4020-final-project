"""How LCDv2 codes "none" before and after the 2 September 2025 v2 switch (the blank-field rule in
src/weather.py). Routine (FM-15) reports only, all 60 station-years. No flight labels are read.

Per month: share of reports with blank / "0.00" / "T" precipitation and blank / "CLR" sky condition.
Also: how often the present-weather field reports rain, drizzle or snow when precipitation is blank
(a real "missing" blank would rain about as often as any hour; a coded zero almost never would).

Usage: python -m src.check_lcd_blanks  -> results/lcd_blank_check.json
"""
import json

import numpy as np
import pandas as pd

from src.config import CORE30, RAW_LCD, RESULTS, YEARS

SWITCH = pd.Timestamp("2025-09-02")
COLS = ["DATE", "REPORT_TYPE", "HourlyPrecipitation", "HourlySkyConditions", "HourlyPresentWeatherType"]


def main() -> None:
    parts = []
    for year in YEARS:
        for ap in CORE30:
            r = pd.read_csv(RAW_LCD / f"lcd_{ap}_{year}.csv", usecols=COLS, low_memory=False)
            r = r[r["REPORT_TYPE"].astype(str).str.strip() == "FM-15"]
            dt = pd.to_datetime(r["DATE"])
            pr = r["HourlyPrecipitation"].astype("string").str.strip()
            sky = r["HourlySkyConditions"].astype("string").str.strip()
            parts.append(pd.DataFrame({
                "airport": ap, "month": dt.dt.strftime("%Y-%m").values,
                "period": np.where(dt >= SWITCH, "after_switch", "before_switch"),
                "precip_blank": pr.isna().values,
                "precip_zero": (pd.to_numeric(pr, errors="coerce") == 0).fillna(False).values,
                "precip_trace": pr.eq("T").fillna(False).values,
                "precip_positive": (pd.to_numeric(pr.str.replace(r"[A-Za-z*]+$", "", regex=True),
                                                  errors="coerce") > 0).fillna(False).values,
                "sky_blank": sky.isna().values,
                "sky_clr": sky.fillna("").str.contains("CLR").values,
                "wx_rain_or_snow": r["HourlyPresentWeatherType"].astype("string").fillna("")
                                   .str.contains(r"RA|DZ|SN").values}))
    d = pd.concat(parts, ignore_index=True)
    cols = ["precip_blank", "precip_zero", "precip_trace", "precip_positive", "sky_blank", "sky_clr"]
    out = {
        "switch_date": str(SWITCH.date()), "report_type": "FM-15", "n_reports": int(len(d)),
        "documentation": {
            "source": "LCDv2 dataset documentation (NCEI), lcdv2_DOCUMENTATION.pdf, downloaded 2026-11-27",
            "precip_p12": "0 = Precipitation measurement taken; no measurable precipitation ... "
                          "Blank = Value is missing or unreported; do not assume 0.0 precipitation",
            "sky_p10": "by definition when clear skies are reported it will be reported as only one layer as CLR-00"},
        "by_period": d.groupby("period")[cols].mean().round(4).to_dict("index"),
        "by_month": d.groupby("month")[cols].mean().round(4).to_dict("index"),
        "rain_or_snow_reported_when": {
            p: {"precip_blank": float(g.loc[g["precip_blank"], "wx_rain_or_snow"].mean()),
                "precip_positive": float(g.loc[g["precip_positive"], "wx_rain_or_snow"].mean()),
                "any_report": float(g["wx_rain_or_snow"].mean())}
            for p, g in d.groupby("period")},
        "airports_with_any_zero_after_switch": sorted(d.loc[(d.period == "after_switch") & d.precip_zero, "airport"].unique().tolist()),
        "airports_with_any_clr_after_switch": sorted(d.loc[(d.period == "after_switch") & d.sky_clr, "airport"].unique().tolist()),
        "sky_blank_after_switch_by_airport": d[d.period == "after_switch"].groupby("airport")["sky_blank"].mean().round(3).to_dict(),
    }
    json.dump(out, open(RESULTS / "lcd_blank_check.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("by_period", "rain_or_snow_reported_when",
                                          "airports_with_any_zero_after_switch", "airports_with_any_clr_after_switch")}, indent=1))


if __name__ == "__main__":
    main()
