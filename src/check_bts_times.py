"""Confirm what the BTS time fields are, using the data itself (results/bts_time_check.json).

Claims checked on the cleaned 2024 Core 30 table:
  * CRSDepTime/DepTime/CRSArrTime/ArrTime are hhmm; 2400 occurs (midnight at end of day).
  * They are local clock time at the airport: converting the scheduled departure to UTC and adding
    DepDelay minutes reproduces the DepTime clock reading (allowing 2400/0000 and midnight roll-over)
    for essentially every flight, including flights on the daylight-saving changeover days.
  * Block time check: scheduled arrival UTC - scheduled departure UTC (via airport time zones) is
    positive and consistent with Distance (no time-zone mix-up would survive this).
"""
import json

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS, TRAIN_YEAR
from src.cutoff import local_to_utc_series


def hhmm_from_utc(ts_utc: pd.Series, iata: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=ts_utc.index)
    from src.cutoff import airport_tz
    for code, idx in iata.groupby(iata).groups.items():
        loc = ts_utc.loc[idx].dt.tz_convert(airport_tz(code))
        out.loc[idx] = loc.dt.hour * 100 + loc.dt.minute
    return out


def main() -> None:
    df = pd.read_parquet(PROCESSED / f"bts_core30_{TRAIN_YEAR}.parquet")
    for c in ["CRSDepTime", "DepTime", "CRSArrTime", "ArrTime"]:
        v = df[c].dropna().astype(int)
        assert ((v // 100) <= 24).all() and ((v % 100) < 60).all(), c
    dep_utc = local_to_utc_series(df["FlightDate"], df["CRSDepTime"], df["Origin"])
    arr_utc = local_to_utc_series(df["FlightDate"], df["CRSArrTime"], df["Dest"])
    arr_utc = arr_utc.where(arr_utc >= dep_utc, arr_utc + pd.Timedelta(days=1))
    block_h = (arr_utc - dep_utc).dt.total_seconds() / 3600
    # actual departure = scheduled + DepDelay, read back on the origin clock
    act_dep_utc = dep_utc + pd.to_timedelta(df["DepDelay"], unit="m")
    pred_dep_hhmm = hhmm_from_utc(act_dep_utc, df["Origin"])
    dep_hhmm = df["DepTime"].astype(float).replace(2400.0, 0.0)
    match = (pred_dep_hhmm == dep_hhmm)
    dst_days = df["FlightDate"].dt.strftime("%Y-%m-%d").isin([f"{TRAIN_YEAR}-03-10", f"{TRAIN_YEAR}-11-03"])
    act_arr_utc = arr_utc + pd.to_timedelta(df["ArrDelay"], unit="m")
    pred_arr_hhmm = hhmm_from_utc(act_arr_utc, df["Dest"])
    arr_hhmm = df["ArrTime"].astype(float).replace(2400.0, 0.0)
    match_arr = (pred_arr_hhmm == arr_hhmm)
    speed = df["Distance"] / block_h
    out = {
        "n": int(len(df)),
        "crs_dep_2400": int((df["CRSDepTime"] == 2400).sum()), "dep_time_2400": int((df["DepTime"] == 2400).sum()),
        "crs_arr_2400": int((df["CRSArrTime"] == 2400).sum()), "arr_time_2400": int((df["ArrTime"] == 2400).sum()),
        "dep_clock_matches_sched_plus_delay_pct": round(100 * float(match.mean()), 4),
        "dep_clock_matches_on_dst_days_pct": round(100 * float(match[dst_days].mean()), 4),
        "n_flights_on_dst_days": int(dst_days.sum()),
        "arr_clock_matches_sched_plus_delay_pct": round(100 * float(match_arr.mean()), 4),
        "arr_clock_matches_on_dst_days_pct": round(100 * float(match_arr[dst_days].mean()), 4),
        "scheduled_block_hours_min": float(block_h.min()), "scheduled_block_hours_max": float(block_h.max()),
        "scheduled_block_hours_median": float(block_h.median()),
        "flights_crossing_midnight_utc_rollover": int((local_to_utc_series(df["FlightDate"], df["CRSArrTime"], df["Dest"]) < dep_utc).sum()),
        "implied_speed_mph_p1": float(speed.quantile(0.01)), "implied_speed_mph_p99": float(speed.quantile(0.99)),
        "n_implied_speed_over_700mph": int((speed > 700).sum()),
        "n_block_under_30min": int((block_h < 0.5).sum()),
        "dep_mismatch_examples": df.loc[~match, ["FlightDate", "Origin", "CRSDepTime", "DepDelay", "DepTime"]].head(5).astype(str).to_dict("records"),
    }
    json.dump(out, open(RESULTS / "bts_time_check.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
