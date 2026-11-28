"""Paired comparisons for the paper (feedback step 2): 3 models x 3 prediction points plus the floors.

--set cv    2024 out-of-fold predictions on the 1M-flight subsample (results/oof_*.parquet)
--set test  the single 2025 pass (data/processed/test_predictions_2025.parquet, from src.test_pass)

Every model and every gap is scored on the same resampled blocks in each replicate (src.bootstrap.
contrast_bootstrap), so all gaps are paired:
  information  per model: morning of - week out, two hours out - morning of, two hours out - week out
  flexibility  per point: forest - logistic, boosting - logistic, boosting - forest
  difference of gaps  (boosting - logistic at two hours out) - (boosting - logistic at week out), the
               feedback's test of "does boosting's lead grow"; also for the forest and for morning of
  floor        logistic at week out - route-and-hour floor
Blocks: calendar day (main) and ISO week (robustness: does dependence between neighbouring days matter).
Subset: matched-inbound flights only (inbound leg found), day blocks, the conservative two-hours-out gain.

Usage: python -m src.evaluate --set cv|test  -> results/compare_{set}.json
"""
import argparse
import json
import time

import pandas as pd
from joblib import Parallel, delayed

from src.bootstrap import N_BOOT, SEED, contrast_bootstrap
from src.config import PROCESSED, RESULTS, TEST_YEAR, TRAIN_YEAR
from src.models import MAIN_POINTS, MODELS

SHORT = {"week_out": "week", "morning_of": "morning", "two_hours_out_wx": "two"}


def key(model: str, point: str) -> str:
    return f"{model}@{SHORT[point]}"


def contrasts() -> dict:
    c = {}
    for m in MODELS:
        c[f"info:{m}:morning-week"] = {key(m, "morning_of"): 1, key(m, "week_out"): -1}
        c[f"info:{m}:two-morning"] = {key(m, "two_hours_out_wx"): 1, key(m, "morning_of"): -1}
        c[f"info:{m}:two-week"] = {key(m, "two_hours_out_wx"): 1, key(m, "week_out"): -1}
    for p in MAIN_POINTS:
        s = SHORT[p]
        c[f"flex:{s}:rf-logistic"] = {key("rf", p): 1, key("logistic", p): -1}
        c[f"flex:{s}:hgb-logistic"] = {key("hgb", p): 1, key("logistic", p): -1}
        c[f"flex:{s}:hgb-rf"] = {key("hgb", p): 1, key("rf", p): -1}
    for m in ("hgb", "rf"):
        for later in ("two_hours_out_wx", "morning_of"):
            c[f"dog:{m}:{SHORT[later]}-week"] = {key(m, later): 1, key("logistic", later): -1,
                                                 key(m, "week_out"): -1, key("logistic", "week_out"): 1}
    for m in MODELS:  # each model a week out against the route-and-hour floor
        c[f"floor:{m}@week-floor"] = {key(m, "week_out"): 1, "floor": -1}
    return c


def load_cv() -> pd.DataFrame:
    base = pd.read_parquet(RESULTS / "oof_week_out.parquet")
    df = base[["FlightDate", "week", "y"]].copy()
    df["floor"] = base["p_floor_route_hour"]
    for p in MAIN_POINTS:
        lo = pd.read_parquet(RESULTS / f"oof_{p}.parquet")
        assert (lo["y"].values == df["y"].values).all() and (lo["FlightDate"].values == df["FlightDate"].values).all()
        df[key("logistic", p)] = lo["p"]
        for m in ("rf", "hgb"):
            t = pd.read_parquet(RESULTS / f"oof_{m}_{p}.parquet")
            assert (t["y"].values == df["y"].values).all() and (t["fold"].values == lo["fold"].values).all()
            df[key(m, p)] = t["p"]
    known = (pd.read_parquet(PROCESSED / f"feat_two_hours_out_{TRAIN_YEAR}.parquet", columns=["y", "inbound_known"])
             .sample(n=len(df), random_state=SEED).reset_index(drop=True))
    assert (known["y"].values == df["y"].values).all()
    df["inbound_known"] = known["inbound_known"].values
    return df


def load_test() -> pd.DataFrame:
    t = pd.read_parquet(PROCESSED / f"test_predictions_{TEST_YEAR}.parquet")
    df = t[["FlightDate", "week", "y", "inbound_known"]].copy()
    df["floor"] = t["p_floor_route_hour"]
    for m in MODELS:
        for p in MAIN_POINTS:
            df[key(m, p)] = t[f"p_{m}_{p}"]
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["cv", "test"], required=True)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    df = load_cv() if args.set == "cv" else load_test()
    names = ["floor"] + [key(m, p) for m in MODELS for p in MAIN_POINTS]
    out = {"set": args.set, "year": TRAIN_YEAR if args.set == "cv" else TEST_YEAR, "n_rows": int(len(df)),
           "delay_rate": float(df["y"].mean()), "models": names, "runs": {}}
    days = pd.to_datetime(df["FlightDate"]).dt.normalize().to_numpy()
    m = df["inbound_known"].to_numpy() == 1
    runs = {"day": (days, slice(None)), "week": (df["week"].astype(str).to_numpy(), slice(None)),
            "day_matched_inbound": (days, m)}
    def one(blocks, rows):
        sub = df[rows] if not isinstance(rows, slice) else df
        scores = {k: sub[k].to_numpy() for k in names}
        r = contrast_bootstrap(blocks[rows], sub["y"].to_numpy(), scores, contrasts(), n_boot=args.n_boot, seed=SEED)
        r["share_of_rows"] = float(len(sub) / len(df))
        r["delay_rate"] = float(sub["y"].mean())
        return r

    t0 = time.time()
    res = Parallel(n_jobs=len(runs))(delayed(one)(b, rows) for b, rows in runs.values())
    for run, r in zip(runs, res):
        out["runs"][run] = r
        a = r["metrics"]["auc"]
        print(f"[{run}] {r['n_rows']:,} rows, {r['n_blocks']} blocks ({time.time() - t0:.0f}s total)", flush=True)
        for k in names:
            x = a["models"][k]
            print(f"   {k:18s} AUC {x['estimate']:.4f} [{x['ci_low']:.4f}, {x['ci_high']:.4f}]", flush=True)
        for k, x in a["contrasts"].items():
            print(f"   {k:28s} {x['estimate']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}]", flush=True)
    json.dump(out, open(RESULTS / f"compare_{args.set}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
