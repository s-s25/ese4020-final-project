"""Load the raw BTS monthly zips, keep the columns we use, and write Parquet tables.

Outputs (data/processed/):
  bts_full_{year}.parquet    every domestic flight (all airports), needed for inbound legs
  bts_core30_{year}.parquet  Core 30 -> Core 30 flights, cancelled/diverted dropped, with
                             the week-out features, the target and the week group
and results/data_summary.json with the counts the proposal reported.

Usage: python -m src.clean_bts
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BTS_COLUMNS, CORE30, PROCESSED, RAW_BTS, RESULTS, TEST_YEAR, TRAIN_YEAR, YEARS

DTYPES = {
    "Year": "int16", "Month": "int8", "DayofMonth": "int8", "DayOfWeek": "int8",
    "FlightDate": "string", "Reporting_Airline": "string", "Tail_Number": "string",
    "Origin": "string", "Dest": "string",
    "CRSDepTime": "int16", "DepTime": "float32", "DepDelay": "float32",
    "CRSArrTime": "int16", "ArrTime": "float32", "ArrDelay": "float32", "ArrDel15": "float32",
    "Cancelled": "float32", "Diverted": "float32", "Distance": "float32",
}

WEEK_OUT_FEATURES = ["Reporting_Airline", "Origin", "Dest", "dep_hour", "DayOfWeek", "Month", "Distance"]


def read_month(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
        assert len(csvs) == 1, csvs
        with z.open(csvs[0]) as f:
            header = pd.read_csv(f, nrows=0)
        ncols = header.shape[1]
        with z.open(csvs[0]) as f:
            df = pd.read_csv(f, usecols=BTS_COLUMNS, dtype=DTYPES)
    df.attrs["ncols_raw"] = ncols
    return df


def dep_hour(crs_dep_time: pd.Series) -> pd.Series:
    """Scheduled departure hour from hhmm; BTS uses 2400 for midnight, which we map to 0."""
    return ((crs_dep_time // 100) % 24).astype("int8")


def week_group(flight_date: pd.Series) -> pd.Series:
    """Calendar-week label 'YYYY-Www' (ISO week, Monday start) used for GroupKFold."""
    iso = flight_date.dt.isocalendar()
    return (iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)).astype("string")


def build_core30(full: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    core = full[full["Origin"].isin(CORE30) & full["Dest"].isin(CORE30)].copy()
    n_core = len(core)
    cancelled = int((core["Cancelled"] == 1).sum())
    diverted = int((core["Diverted"] == 1).sum())
    both = int(((core["Cancelled"] == 1) & (core["Diverted"] == 1)).sum())
    core = core[(core["Cancelled"] != 1) & (core["Diverted"] != 1)].copy()
    missing_target = int(core["ArrDel15"].isna().sum())
    core = core[core["ArrDel15"].notna()].copy()
    core["dep_hour"] = dep_hour(core["CRSDepTime"])
    core["week"] = week_group(core["FlightDate"])
    core["y"] = core["ArrDel15"].astype("int8")
    info = {
        "n_core30_all": n_core,
        "cancelled": cancelled, "cancelled_pct": round(100 * cancelled / n_core, 2),
        "diverted": diverted, "diverted_pct": round(100 * diverted / n_core, 2),
        "cancelled_and_diverted": both,
        "dropped_missing_target_after_cancel_divert": missing_target,
        "n_after_drop": int(len(core)),
        "tail_number_missing": int(core["Tail_Number"].isna().sum()),
        "crs_dep_time_2400": int((core["CRSDepTime"] == 2400).sum()),
        "n_weeks": int(core["week"].nunique()),
        "n_days": int(core["FlightDate"].nunique()),
    }
    return core.reset_index(drop=True), info


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {"core30_airports": CORE30, "week_out_features": WEEK_OUT_FEATURES,
               "n_inputs_week_out": len(WEEK_OUT_FEATURES), "target": "ArrDel15", "years": {}}
    for year in YEARS:
        parts = []
        ncols = set()
        for m in range(1, 13):
            p = RAW_BTS / f"bts_{year}_{m:02d}.zip"
            df = read_month(p)
            ncols.add(df.attrs["ncols_raw"])
            parts.append(df)
            print(f"{p.name}: {len(df):,} rows, {df.attrs['ncols_raw']} raw columns", flush=True)
        full = pd.concat(parts, ignore_index=True)
        full["FlightDate"] = pd.to_datetime(full["FlightDate"])
        assert (full["Year"] == year).all()
        full.to_parquet(PROCESSED / f"bts_full_{year}.parquet", index=False)
        core, info = build_core30(full)
        core.to_parquet(PROCESSED / f"bts_core30_{year}.parquet", index=False)
        info = {"n_full_file": int(len(full)), "raw_columns_per_csv": sorted(ncols),
                "full_shape": [int(len(full)), int(full.shape[1])], **info,
                "core30_shape": [int(len(core)), int(core.shape[1])],
                "feature_table_shape_week_out": [int(len(core)), len(WEEK_OUT_FEATURES)]}
        if year == TRAIN_YEAR:
            info["delay_rate_pct"] = round(100 * float(core["y"].mean()), 2)
        else:
            # 2025 is the test set: record only the count (the proposal already reports its rate).
            info["note"] = "test year: outcome rate deliberately not computed here"
        summary["years"][str(year)] = info
        print(json.dumps(info, indent=1), flush=True)
        del full, core, parts
    summary["train_year"] = TRAIN_YEAR
    summary["test_year"] = TEST_YEAR
    with open(RESULTS / "data_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
