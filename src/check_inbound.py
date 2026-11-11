"""Inbound-leg matching check (two hours out): why ~6% of Core 30 flights get no inbound leg, and
whether the matched inbound legs are real (cancelled or diverted previous legs, schedule overlaps).

Recomputes the same match as src.features_two_hours_out (previous flight of the tail in the full
BTS file, ordered by scheduled UTC departure) and breaks the outcomes down.
Usage: python -m src.check_inbound  -> results/inbound_check.json
"""
import json

import numpy as np
import pandas as pd

from src.config import CORE30, PROCESSED, RESULTS, YEARS
from src.features_two_hours_out import MAX_TURN_HOURS, add_utc_times


def check(year: int) -> dict:
    full = pd.read_parquet(PROCESSED / f"bts_full_{year}.parquet")
    n_full = len(full)
    n_no_tail = int(full["Tail_Number"].isna().sum())
    full = add_utc_times(full[full["Tail_Number"].notna()])
    full = full.sort_values(["Tail_Number", "sched_dep_utc"]).reset_index(drop=True)
    prev = full.groupby("Tail_Number").shift(1)
    has_prev = prev["Origin"].notna()
    turn = (full["sched_dep_utc"] - prev["sched_arr_utc"]).dt.total_seconds() / 60
    same_ap = (prev["Dest"] == full["Origin"]).fillna(False).astype(bool)
    reason = np.select(
        [~has_prev.to_numpy(), ~same_ap.to_numpy(), (turn < 0).to_numpy(), (turn > MAX_TURN_HOURS * 60).to_numpy()],
        ["first_flight_of_tail_in_year", "previous_leg_ends_elsewhere", "overlaps_previous_leg", "turn_over_24h"],
        default="matched")
    full["reason"] = reason
    full["prev_cancelled"] = prev["Cancelled"].eq(1).fillna(False).astype(bool)
    full["prev_diverted"] = prev["Diverted"].eq(1).fillna(False).astype(bool)
    full["prev_carrier_same"] = prev["Reporting_Airline"].eq(full["Reporting_Airline"]).fillna(False).astype(bool)
    # "elsewhere": does skipping cancelled legs repair the chain? look back past cancelled legs
    nc = full[full["Cancelled"] != 1]
    prev_nc = nc.groupby("Tail_Number").shift(1)
    full["prev_noncancelled_dest_ok"] = False
    full.loc[nc.index, "prev_noncancelled_dest_ok"] = (prev_nc["Dest"] == nc["Origin"]).fillna(False).astype(bool).values

    core_mask = (full["Origin"].isin(CORE30) & full["Dest"].isin(CORE30)
                 & (full["Cancelled"] != 1) & (full["Diverted"] != 1))
    core = full[core_mask]
    ends_elsewhere = core[core.reason == "previous_leg_ends_elsewhere"]
    matched = core[core.reason == "matched"]
    first_day = core["FlightDate"].dt.dayofyear == 1
    return {
        "n_full": int(n_full), "full_rows_without_tail": n_no_tail,
        "n_core30_flown": int(len(core)),
        "reason_share": core["reason"].value_counts(normalize=True).round(5).to_dict(),
        "reason_count": core["reason"].value_counts().to_dict(),
        "first_flight_of_tail_on_jan_1_share_of_that_reason": float(first_day[core.reason == "first_flight_of_tail_in_year"].mean()),
        "ends_elsewhere_fixed_by_skipping_cancelled_legs_share": float(ends_elsewhere["prev_noncancelled_dest_ok"].mean()),
        "ends_elsewhere_prev_leg_other_carrier_share": float((~ends_elsewhere["prev_carrier_same"]).mean()),
        "matched_prev_leg_cancelled_share": float(matched["prev_cancelled"].mean()),
        "matched_prev_leg_diverted_share": float(matched["prev_diverted"].mean()),
        "matched_prev_leg_other_carrier_share": float((~matched["prev_carrier_same"]).mean()),
        "unknown_rate_by_carrier": core.assign(u=core.reason != "matched").groupby("Reporting_Airline")["u"].mean().round(4).sort_values().to_dict(),
        "delay_rate_matched": float(matched["ArrDel15"].mean()),
        "delay_rate_unmatched": float(core.loc[core.reason != "matched", "ArrDel15"].mean()),
    }


def main() -> None:
    out = {str(y): check(y) for y in YEARS}
    json.dump(out, open(RESULTS / "inbound_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
