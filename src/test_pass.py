"""The single 2025 test pass: score every frozen model on 2025 once and save the predictions.

Guards: refuses to run if the git working tree has uncommitted changes to tracked files (so the
predictions belong to one recorded commit) or if the predictions already exist (one pass only;
--force exists but is for a crashed run, not for a second look). Every model was fit on all of 2024
(src.refit) with settings chosen by 2024 cross-validation; nothing here is tuned.

Floors: each (Origin, Dest, dep_hour)'s 2024 delay rate (2024 overall rate if unseen) and always "on time".

Outputs: data/processed/test_predictions_2025.parquet (gitignored; 2.3M rows: day, week, label, matched-
inbound flag and one score column per model and point) and results/test_pass.json (commit, timings,
2025 delay rate, row checks).
Usage: python -m src.test_pass
"""
import argparse
import json
import subprocess
import time

import joblib
import numpy as np
import pandas as pd

from src.baseline_week_out import POINTS, route_hour_floor
from src.config import PROCESSED, RESULTS, ROOT, TEST_YEAR, TRAIN_YEAR
from src.models import MAIN_POINTS, MODELS
from src.refit import MODEL_DIR

OUT = PROCESSED / f"test_predictions_{TEST_YEAR}.parquet"
KEY = ["FlightDate", "Origin", "Dest", "CRSDepTime", "Reporting_Airline", "y"]


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite after a crashed run only")
    args = ap.parse_args()
    dirty = git("status", "--porcelain", "--untracked-files=no")
    assert not dirty, f"commit (freeze) before the test pass:\n{dirty}"
    assert args.force or not OUT.exists(), f"{OUT} exists: the 2025 pass has already been made"
    commit, tags = git("rev-parse", "HEAD"), git("tag", "--points-at", "HEAD").split()
    t0 = time.time()

    ref = None
    cols = {}
    for point in MAIN_POINTS:
        spec = POINTS[point]
        feats = spec["cat"] + spec["num"]
        extra = ["inbound_known"] if "inbound_known" in feats else []
        df = pd.read_parquet(PROCESSED / spec["table"].format(year=TEST_YEAR),
                             columns=list(dict.fromkeys(KEY + ["week", "dep_hour"] + feats)))
        if ref is None:
            ref = df[KEY + ["week", "dep_hour"]].reset_index(drop=True)
        else:  # every point scores the same flights in the same order
            for c in KEY:
                assert (df[c].astype(str).values == ref[c].astype(str).values).all(), (point, c)
        if extra:
            cols["inbound_known"] = df["inbound_known"].to_numpy().astype(np.int8)
        for model in MODELS:
            pipe = joblib.load(MODEL_DIR / f"{model}_{point}.joblib")
            cols[f"p_{model}_{point}"] = pipe.predict_proba(df[feats])[:, 1].astype(np.float32)
            print(f"scored {model} {point} ({time.time() - t0:.0f}s)", flush=True)

    train = pd.read_parquet(PROCESSED / f"bts_core30_{TRAIN_YEAR}.parquet", columns=["Origin", "Dest", "dep_hour", "y"])
    floor = route_hour_floor(train, ref[["Origin", "Dest", "dep_hour"]])
    out = pd.DataFrame({"FlightDate": pd.to_datetime(ref["FlightDate"]), "week": ref["week"].astype(str),
                        "y": ref["y"].to_numpy().astype(np.int8), **cols,
                        "p_floor_route_hour": floor.astype(np.float32),
                        "p_floor_ontime": np.zeros(len(ref), dtype=np.float32)})
    assert out.notna().all().all()
    out.to_parquet(OUT, index=False)
    info = {"test_year": TEST_YEAR, "commit": commit, "tags_at_commit": tags, "n_rows": int(len(out)),
            "n_days": int(out["FlightDate"].nunique()), "n_weeks": int(out["week"].nunique()),
            "delay_rate": float(out["y"].mean()), "matched_inbound_share": float(out["inbound_known"].mean()),
            "floor_route_hour_unseen_share": float((~ref.set_index(["Origin", "Dest", "dep_hour"]).index.isin(
                train.set_index(["Origin", "Dest", "dep_hour"]).index)).mean()),
            "score_columns": [c for c in out.columns if c.startswith("p_")], "wall_seconds": time.time() - t0}
    json.dump(info, open(RESULTS / "test_pass.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
