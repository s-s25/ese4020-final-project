"""NOAA LCDv2 -> one hourly weather table, and the weather join through the one cutoff rule.

Load: routine (FM-15) and special (FM-16) METAR reports from all 60 station-years. DATE is local
standard time (results/timezones.md) and becomes UTC via src.cutoff.lcd_to_utc_series. A timestamp
that occurs twice in a file (the fall-back-day artifact) keeps the later row, as documented.

Six variables per airport (v2 units are metric):
  wx_temp     dry-bulb temperature, degC, clipped to [-45, 55]
  wx_vis      visibility, km, clipped to [0, 16.1] (16.09 km = 10 statute miles, the reporting cap)
  wx_wind     wind speed, m/s, clipped to [0, 50]
  wx_precip   log1p(hourly precipitation in mm); trace "T" counts as 0; clipped to [0, 100] mm first
  wx_ceil     ceiling: lowest broken/overcast/vertical-visibility layer, km, capped at 3.7 (~12,000 ft);
              no such layer = 3.7
  wx_adverse  1 if the present-weather code reports thunder, snow, freezing precipitation, ice
              pellets or hail (TS, SN, FZ, PL, GR, GS, IC, SG), else 0

Blank fields (rule fixed on 2026-11-27, before any 2025 label was used; evidence in
results/lcd_blank_check.json, from src.check_lcd_blanks):
  A blank HourlyPrecipitation in a report counts as 0 mm, and a blank HourlySkyConditions as no ceiling
  (CEIL_CAP_KM), in both years. The LCDv2 documentation (p. 12, "Precipitation Indicators") says
  "Blank = Value is missing or unreported; do not assume 0.0 precipitation", and clear sky is written
  "CLR-00" (p. 10). That holds through August 2025 (blanks are 1-10% of routine reports and "0.00" is
  common), but from the 2 September 2025 v2 switch the files contain no "0.00" and no "CLR" at all, while
  ~91% of routine reports have blank precipitation and blank sky rises by about the old CLR share. So after
  the switch a blank is the feed's zero / clear sky. Before the switch, setting the rare blanks to 0 mm / no
  ceiling equals the training-fold median the baseline already imputed (0 mm and 3.7 km in every fold), so
  the 2024 inputs every model sees are unchanged by this rule.

Join: for each flight and each end (o = origin, d = destination), the latest report at that airport
strictly before the flight's cutoff (src.cutoff.latest_before_cutoff, merge_asof with
allow_exact_matches=False). A report older than MAX_STALE_HOURS before the cutoff counts as missing
(feed gaps); missing values are imputed with the training-fold median inside the model pipeline.

Usage: python -m src.weather   -> data/processed/weather_hourly.parquet,
                                  data/processed/feat_morning_of_{year}.parquet,
                                  data/processed/feat_two_hours_out_wx_{year}.parquet,
                                  results/weather_summary.json
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.config import CORE30, PROCESSED, RAW_LCD, RESULTS, YEARS
from src.cutoff import (MORNING_LOCAL_HOUR, TWO_HOURS, latest_before_cutoff, lcd_to_utc_series,
                        local_to_utc_series)

WX_VARS = ["wx_temp", "wx_vis", "wx_wind", "wx_precip", "wx_ceil", "wx_adverse"]
WX_COLS = [f"{v.replace('wx_', 'wx_o_')}" for v in WX_VARS] + [f"{v.replace('wx_', 'wx_d_')}" for v in WX_VARS]
REPORT_TYPES = {"FM-15", "FM-16"}
MAX_STALE_HOURS = 3
CEIL_CAP_KM = 3.7
LCD_USECOLS = ["DATE", "REPORT_TYPE", "HourlyDryBulbTemperature", "HourlyVisibility", "HourlyWindSpeed",
               "HourlyPrecipitation", "HourlySkyConditions", "HourlyPresentWeatherType"]
_ADVERSE = re.compile(r"TS|SN|FZ|PL|GR|GS|IC|SG")
_CEIL = re.compile(r"(?:BKN|OVC|VV):\d+\s+([\d.]+)")


def to_num(s: pd.Series) -> pd.Series:
    """LCD numeric field -> float. 'T' (trace) -> 0; trailing flags ('s' suspect, 'V' variable) dropped."""
    s = s.astype("string").str.strip().replace({"T": "0"})
    return pd.to_numeric(s.str.replace(r"[A-Za-z*]+$", "", regex=True), errors="coerce").astype("float64")


def ceiling_km(sky: pd.Series) -> pd.Series:
    """Lowest BKN/OVC/VV layer in km (LCDv2 heights are hundreds of metres); none -> CEIL_CAP_KM.
    A missing sky field stays missing."""
    def one(x):
        if pd.isna(x):
            return np.nan
        h = [float(v) / 10 for v in _CEIL.findall(str(x))]
        return min(min(h), CEIL_CAP_KM) if h else CEIL_CAP_KM
    return sky.map(one).astype("float64")


def adverse(pw: pd.Series) -> pd.Series:
    return pw.astype("string").fillna("").str.contains(_ADVERSE).astype("int8")


def parse_station_year(raw: pd.DataFrame, iata: str) -> pd.DataFrame:
    raw = raw[raw["REPORT_TYPE"].astype(str).str.strip().isin(REPORT_TYPES)].copy()
    out = pd.DataFrame({
        "airport": iata,
        "obs_utc": lcd_to_utc_series(raw["DATE"], iata),
        "wx_temp": to_num(raw["HourlyDryBulbTemperature"]).clip(-45, 55),
        "wx_vis": to_num(raw["HourlyVisibility"]).clip(0, 16.1),
        "wx_wind": to_num(raw["HourlyWindSpeed"]).clip(0, 50),
        # blank field -> none (0 mm / no ceiling): see "Blank fields" above
        "wx_precip": np.log1p(to_num(raw["HourlyPrecipitation"]).fillna(0.0).clip(0, 100)),
        "wx_ceil": ceiling_km(raw["HourlySkyConditions"]).fillna(CEIL_CAP_KM),
        "wx_adverse": adverse(raw["HourlyPresentWeatherType"]),
    }, index=raw.index)
    # out-of-range raw values (e.g. dry bulb 272) are errors, not extremes: treat as missing, not clipped
    t = to_num(raw["HourlyDryBulbTemperature"])
    out.loc[(t < -60) | (t > 60), "wx_temp"] = np.nan
    v = to_num(raw["HourlyVisibility"])
    out.loc[v > 20, "wx_vis"] = np.nan
    return out


def load_weather() -> tuple[pd.DataFrame, dict]:
    parts, raw_rows, raw_cols = [], 0, set()
    for year in YEARS:
        for ap in CORE30:
            f = RAW_LCD / f"lcd_{ap}_{year}.csv"
            ncol = len(pd.read_csv(f, nrows=0).columns)
            raw_cols.add(ncol)
            raw = pd.read_csv(f, usecols=LCD_USECOLS, low_memory=False)
            raw_rows += len(raw)
            parts.append(parse_station_year(raw, ap))
    wx = pd.concat(parts, ignore_index=True)
    n_before = len(wx)
    wx = wx.drop_duplicates(["airport", "obs_utc"], keep="last").sort_values(["airport", "obs_utc"])
    wx = wx.reset_index(drop=True)
    info = {"n_station_years": len(YEARS) * len(CORE30), "raw_rows_all_report_types": int(raw_rows),
            "raw_columns_per_file": sorted(raw_cols), "n_metar_rows": int(n_before),
            "n_duplicate_utc_dropped": int(n_before - len(wx)), "hourly_table_shape": list(wx.shape),
            "missing_share": wx[WX_VARS].isna().mean().round(4).to_dict(),
            "adverse_share": float(wx["wx_adverse"].mean()),
            "median_minutes_between_reports": float(wx.groupby("airport")["obs_utc"].diff().dt.total_seconds().median() / 60)}
    return wx, info


def join_end(flights: pd.DataFrame, cutoff_col: str, wx: pd.DataFrame, end: str) -> pd.DataFrame:
    """Weather at one end ('o' origin / 'd' destination): latest report strictly before the cutoff."""
    col = "Origin" if end == "o" else "Dest"
    left = flights[[cutoff_col]].assign(airport=flights[col].astype(str).values)
    right = wx.rename(columns={"obs_utc": "_obs"})
    m = latest_before_cutoff(left, cutoff_col, right, "_obs", by="airport")
    stale = (m[cutoff_col] - m["_obs"]) > pd.Timedelta(hours=MAX_STALE_HOURS)
    vals = m[WX_VARS].astype("float32")
    vals.loc[stale.fillna(True).values] = np.nan  # no report, or older than MAX_STALE_HOURS
    vals.columns = [c.replace("wx_", f"wx_{end}_") for c in WX_VARS]
    vals[f"_age_{end}_min"] = ((m[cutoff_col] - m["_obs"]).dt.total_seconds() / 60).astype("float32")
    return vals


def add_weather(flights: pd.DataFrame, cutoff_col: str, wx: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    o, d = join_end(flights, cutoff_col, wx, "o"), join_end(flights, cutoff_col, wx, "d")
    age = pd.concat([o.pop("_age_o_min"), d.pop("_age_d_min")], axis=1)
    # leakage check: every report used is strictly before the cutoff
    assert (age.min().min() > 0) or age.isna().all().all(), "weather report at or after cutoff"
    out = pd.concat([flights, o, d], axis=1)
    info = {"min_report_age_min": float(np.nanmin(age.values)),
            "median_report_age_min": float(np.nanmedian(age.values)),
            "share_missing_or_stale": out[WX_COLS].isna().mean().round(4).to_dict()}
    return out, info


def main() -> None:
    wx, info = load_weather()
    wx.to_parquet(PROCESSED / "weather_hourly.parquet", index=False)
    print(json.dumps(info, indent=1), flush=True)
    summary = {"load": info, "max_stale_hours": MAX_STALE_HOURS, "join": {}}
    for year in YEARS:
        core = pd.read_parquet(PROCESSED / f"bts_core30_{year}.parquet")
        dep = local_to_utc_series(core["FlightDate"], core["CRSDepTime"], core["Origin"])
        six = local_to_utc_series(core["FlightDate"], pd.Series(MORNING_LOCAL_HOUR * 100, index=core.index),
                                  core["Origin"])
        core["sched_dep_utc"] = dep
        core["cutoff_morning_of_utc"] = six.where(six < dep - TWO_HOURS, dep - TWO_HOURS)
        mo, mo_info = add_weather(core, "cutoff_morning_of_utc", wx)
        assert len(mo) == len(core)
        mo.to_parquet(PROCESSED / f"feat_morning_of_{year}.parquet", index=False)
        mo_info["share_cutoff_is_two_hours_out"] = float((core["cutoff_morning_of_utc"] == dep - TWO_HOURS).mean())
        mo_info["table_shape"] = list(mo.shape)

        two = pd.read_parquet(PROCESSED / f"feat_two_hours_out_{year}.parquet")
        assert (two["CRSDepTime"].values == core["CRSDepTime"].values).all()  # same rows, same order
        tw, tw_info = add_weather(two, "cutoff_two_hours_out_utc", wx)
        tw.to_parquet(PROCESSED / f"feat_two_hours_out_wx_{year}.parquet", index=False)
        tw_info["table_shape"] = list(tw.shape)
        summary["join"][str(year)] = {"morning_of": mo_info, "two_hours_out_wx": tw_info}
        print(year, json.dumps(summary["join"][str(year)], indent=1), flush=True)
    json.dump(summary, open(RESULTS / "weather_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
