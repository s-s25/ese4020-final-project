"""Day-level bootstrap intervals for the logistic baseline and both floors (feedback step 3).

Reads results/oof_{point}.parquet and results/baseline_{point}_cv.json,
writes results/baseline_{point}.json.  Usage: python -m src.run_bootstrap [--point week_out]
"""
import argparse
import json
import time

import pandas as pd

from src.bootstrap import N_BOOT, SEED, day_bootstrap
from src.config import RESULTS

MODELS = {"logistic": "p", "floor_route_hour": "p_floor_route_hour",
          "floor_always_on_time": "p_floor_ontime"}
METRICS = ["auc", "ap", "brier"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", default="week_out")
    point = ap.parse_args().point
    oof = pd.read_parquet(RESULTS / f"oof_{point}.parquet")
    cv = json.load(open(RESULTS / f"baseline_{point}_cv.json"))
    out = {"point": point, "source": f"out-of-fold predictions on the 2024 subsample (results/oof_{point}.parquet)",
           "n_rows": int(len(oof)), "n_days": int(oof["FlightDate"].nunique()),
           "n_boot": N_BOOT, "seed": SEED, "cv": cv, "day_bootstrap": {}, "paired_gaps": {},
           "naive_flight_bootstrap_for_comparison": {}}
    t0 = time.time()
    for name, col in MODELS.items():
        out["day_bootstrap"][name] = {}
        for m in METRICS:
            r = day_bootstrap(oof["FlightDate"], oof["y"], oof[col], m)
            out["day_bootstrap"][name][m] = r
            print(f"{name:22s} {m:6s} {r['estimate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
                  f"({time.time() - t0:.0f}s)", flush=True)
    for m in METRICS:
        r = day_bootstrap(oof["FlightDate"], oof["y"], oof["p"], m, p2=oof["p_floor_route_hour"])
        out["paired_gaps"][f"logistic_minus_route_hour_floor_{m}"] = r
        print(f"gap logistic - route-hour floor {m}: {r['diff_estimate']:.4f} "
              f"[{r['diff_ci_low']:.4f}, {r['diff_ci_high']:.4f}]", flush=True)
    r = day_bootstrap(oof["FlightDate"], oof["y"], oof["p"], "auc", unit="flight")
    out["naive_flight_bootstrap_for_comparison"]["logistic_auc"] = r
    d = out["day_bootstrap"]["logistic"]["auc"]
    out["naive_flight_bootstrap_for_comparison"]["width_ratio_day_over_flight"] = (
        (d["ci_high"] - d["ci_low"]) / (r["ci_high"] - r["ci_low"]))
    print(f"naive per-flight AUC interval: [{r['ci_low']:.4f}, {r['ci_high']:.4f}]; "
          f"day interval is {out['naive_flight_bootstrap_for_comparison']['width_ratio_day_over_flight']:.1f}x wider", flush=True)
    out["wall_seconds"] = time.time() - t0
    with open(RESULTS / f"baseline_{point}.json", "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
