"""Two-hours-out features from BTS alone (stretch goal 1, the BTS-only fallback).

For every Core 30 flight the inbound leg is the previous flight of the same tail number in the
FULL BTS file (all airports), provided it was scheduled to arrive at this flight's origin within
24 h before departure. Status at the cutoff T - 2h uses the one cutoff rule: an inbound event
(actual departure, actual arrival) is known only if its UTC time is strictly before the cutoff.

Features added (4): turn_sched_min (scheduled arrival of inbound -> scheduled departure),
inbound_status in {not_departed, airborne, landed, unknown}, inbound_delay_so_far_min
(landed: arrival delay; airborne: departure delay; not departed: minutes already past its
scheduled departure at the cutoff, at least 0; unknown: 0), inbound_known (0/1).

Usage: python -m src.features_two_hours_out  -> data/processed/feat_two_hours_out_{year}.parquet
Only 2024 is built with outcomes attached; 2025 gets the same feature columns, nothing else.
"""
import json

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS, YEARS
from src.cutoff import TWO_HOURS, is_before_cutoff, local_to_utc_series

MAX_TURN_HOURS = 24


def add_utc_times(full: pd.DataFrame) -> pd.DataFrame:
    full = full.copy()
    full["sched_dep_utc"] = local_to_utc_series(full["FlightDate"], full["CRSDepTime"], full["Origin"])
    arr = local_to_utc_series(full["FlightDate"], full["CRSArrTime"], full["Dest"])
    full["sched_arr_utc"] = arr.where(arr >= full["sched_dep_utc"], arr + pd.Timedelta(days=1))
    # actual events: schedule + BTS delay (verified to match the local clock, results/bts_time_check.json)
    full["act_dep_utc"] = full["sched_dep_utc"] + pd.to_timedelta(full["DepDelay"], unit="m")
    full["act_arr_utc"] = full["sched_arr_utc"] + pd.to_timedelta(full["ArrDelay"], unit="m")
    return full


def build(year: int) -> dict:
    full = pd.read_parquet(PROCESSED / f"bts_full_{year}.parquet")
    full = full[full["Tail_Number"].notna()].copy()          # cancelled flights without a tail
    full = add_utc_times(full)
    full = full.sort_values(["Tail_Number", "sched_dep_utc"]).reset_index(drop=True)
    prev = full.groupby("Tail_Number").shift(1)
    same_tail_prev = prev["Tail_Number"].notna() if "Tail_Number" in prev else full["Tail_Number"].eq(full["Tail_Number"].shift(1))
    turn = (full["sched_dep_utc"] - prev["sched_arr_utc"]).dt.total_seconds() / 60
    ok = (same_tail_prev & (prev["Dest"] == full["Origin"]) & (turn >= 0) & (turn <= MAX_TURN_HOURS * 60))
    cutoff = full["sched_dep_utc"] - TWO_HOURS
    # the rule: each inbound event is known only if strictly before this flight's cutoff
    dep_known = pd.Series(is_before_cutoff(prev["act_dep_utc"], cutoff), index=full.index).fillna(False) & prev["act_dep_utc"].notna()
    arr_known = pd.Series(is_before_cutoff(prev["act_arr_utc"], cutoff), index=full.index).fillna(False) & prev["act_arr_utc"].notna()
    status = np.select([~ok, arr_known, dep_known], ["unknown", "landed", "airborne"], default="not_departed")
    late_so_far = ((cutoff - prev["sched_dep_utc"]).dt.total_seconds() / 60).clip(lower=0)
    delay = np.select([status == "landed", status == "airborne", status == "not_departed"],
                      [prev["ArrDelay"], prev["DepDelay"], late_so_far], default=0.0)
    full["turn_sched_min"] = np.where(ok, turn, np.nan)
    full["inbound_status"] = status
    full["inbound_delay_so_far_min"] = delay.astype(np.float32)
    full["inbound_known"] = ok.astype(np.int8)
    full["cutoff_two_hours_out_utc"] = cutoff
    core = pd.read_parquet(PROCESSED / f"bts_core30_{year}.parquet")
    key = ["FlightDate", "Reporting_Airline", "Tail_Number", "Origin", "Dest", "CRSDepTime"]
    feats = full[key + ["turn_sched_min", "inbound_status", "inbound_delay_so_far_min", "inbound_known",
                        "sched_dep_utc", "cutoff_two_hours_out_utc"]].drop_duplicates(key)
    out = core.merge(feats, on=key, how="left", validate="m:1")
    assert len(out) == len(core)
    out["turn_sched_min"] = out["turn_sched_min"].fillna(out["turn_sched_min"].median()).astype(np.float32)
    out["inbound_status"] = out["inbound_status"].fillna("unknown")
    out["inbound_delay_so_far_min"] = out["inbound_delay_so_far_min"].fillna(0).astype(np.float32)
    out["inbound_known"] = out["inbound_known"].fillna(0).astype(np.int8)
    out.to_parquet(PROCESSED / f"feat_two_hours_out_{year}.parquet", index=False)
    info = {"n": int(len(out)), "inbound_status_share": out["inbound_status"].value_counts(normalize=True).round(4).to_dict(),
            "inbound_known_share": float(out["inbound_known"].mean()),
            "turn_sched_min_median": float(out.loc[out.inbound_known == 1, "turn_sched_min"].median()),
            "n_duplicate_keys_in_full": int(full.duplicated(key).sum())}
    print(year, json.dumps(info, indent=1), flush=True)
    return info


def main() -> None:
    summary = {str(y): build(y) for y in YEARS}
    json.dump(summary, open(RESULTS / "features_two_hours_out.json", "w"), indent=1)


if __name__ == "__main__":
    main()
