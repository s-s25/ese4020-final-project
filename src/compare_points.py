"""Paired comparisons across prediction points (the value-of-information half of the question) and
the matched-inbound robustness check, all on the same out-of-fold 2024 rows.

Every point's baseline run draws the same 1M-row subsample (seed 4020) from tables that share row
order, so the out-of-fold predictions line up row by row (asserted below) and the same 5 week-grouped
folds are used. Gaps use the paired day-level bootstrap (src.bootstrap.day_bootstrap with p2).

Matched-inbound subset: flights whose inbound leg was found (inbound_known = 1, ~94%). The other ~6%
include tail swaps that may only be decided after the cutoff (results/inbound_check.json), so the
"unknown" status could carry post-cutoff information; the gain is re-measured without them.

Usage: python -m src.compare_points  -> results/compare_points.json
"""
import json

import pandas as pd

from src.bootstrap import day_bootstrap
from src.config import PROCESSED, RESULTS, SEED, TRAIN_YEAR

POINTS = ["week_out", "morning_of", "two_hours_out", "two_hours_out_wx"]
PAIRS = [("morning_of", "week_out"), ("two_hours_out_wx", "morning_of"), ("two_hours_out_wx", "week_out"),
         ("two_hours_out_wx", "two_hours_out")]


def load_oof() -> dict[str, pd.DataFrame]:
    oof = {pt: pd.read_parquet(RESULTS / f"oof_{pt}.parquet") for pt in POINTS
           if (RESULTS / f"oof_{pt}.parquet").exists()}
    ref = oof["week_out"]
    for pt, o in oof.items():
        assert (o["y"].values == ref["y"].values).all() and (o["FlightDate"].values == ref["FlightDate"].values).all(), pt
        assert (o["fold"].values == ref["fold"].values).all(), pt
    return oof


def main() -> None:
    oof = load_oof()
    known = (pd.read_parquet(PROCESSED / f"feat_two_hours_out_{TRAIN_YEAR}.parquet", columns=["y", "inbound_known"])
             .sample(n=len(oof["week_out"]), random_state=SEED).reset_index(drop=True))
    assert (known["y"].values == oof["week_out"]["y"].values).all()
    m = known["inbound_known"].values == 1
    ref = oof["week_out"]
    out = {"points": list(oof), "n_rows": int(len(ref)), "paired_gaps": {}, "matched_inbound": {
        "share_rows": float(m.mean()), "n_rows": int(m.sum()),
        "delay_rate_matched": float(ref["y"][m].mean()), "delay_rate_unmatched": float(ref["y"][~m].mean()),
        "auc": {}, "paired_gaps": {}}}
    for a, b in PAIRS:
        if a in oof and b in oof:
            for metric in ("auc", "ap"):
                r = day_bootstrap(ref["FlightDate"], ref["y"], oof[a]["p"], metric, p2=oof[b]["p"])
                out["paired_gaps"][f"{a}_minus_{b}_{metric}"] = r
                print(f"{a} - {b} {metric}: {r['diff_estimate']:+.4f} [{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}]", flush=True)
    sub = ref[m].reset_index(drop=True)
    for pt, o in oof.items():
        r = day_bootstrap(sub["FlightDate"], sub["y"], o["p"][m].reset_index(drop=True), "auc")
        out["matched_inbound"]["auc"][pt] = r
        print(f"matched-inbound {pt}: AUC {r['estimate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]", flush=True)
    r = day_bootstrap(sub["FlightDate"], sub["y"], ref["p_floor_route_hour"][m].reset_index(drop=True), "auc")
    out["matched_inbound"]["auc"]["floor_route_hour"] = r
    for a in ("two_hours_out", "two_hours_out_wx"):
        if a in oof:
            r = day_bootstrap(sub["FlightDate"], sub["y"], oof[a]["p"][m].reset_index(drop=True), "auc",
                              p2=ref["p"][m].reset_index(drop=True))
            out["matched_inbound"]["paired_gaps"][f"{a}_minus_week_out_auc"] = r
            print(f"matched-inbound {a} - week_out AUC: {r['diff_estimate']:+.4f} "
                  f"[{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}]", flush=True)
    json.dump(out, open(RESULTS / "compare_points.json", "w"), indent=1)


if __name__ == "__main__":
    main()
