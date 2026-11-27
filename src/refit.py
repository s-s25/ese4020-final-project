"""Refit each model's chosen setting on all of 2024 (no 2025 rows are read).

Chosen settings: logistic from results/baseline_{point}_cv.json (its CV grid), trees from
results/trees_{model}_{point}_cv.json (src.tune_trees). Fitted pipelines go to models/ (gitignored); a
record of each fit goes to results/refit_{model}_{point}.json.

Usage: python -m src.refit --model logistic [--point week_out ...] [--n-jobs 8]
"""
import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.baseline_week_out import POINTS
from src.config import PROCESSED, RESULTS, ROOT, SEED, TRAIN_YEAR
from src.models import MAIN_POINTS, MODELS, make_model

MODEL_DIR = ROOT / "models"


def chosen_params(model: str, point: str) -> dict:
    if model == "logistic":
        c = json.load(open(RESULTS / f"baseline_{point}_cv.json"))["chosen"]
        return {"penalty": c["penalty"], "C": float(c["C"])}
    return json.load(open(RESULTS / f"trees_{model}_{point}_cv.json"))["chosen"]["params"]


def refit_one(model: str, point: str, n_jobs: int) -> dict:
    spec = POINTS[point]
    cat, num = spec["cat"], spec["num"]
    df = pd.read_parquet(PROCESSED / spec["table"].format(year=TRAIN_YEAR), columns=cat + num + ["y"])
    params = chosen_params(model, point)
    pipe = make_model(model, params, cat, num, n_jobs=n_jobs)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(df[cat + num], df["y"].to_numpy())
        n_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / f"{model}_{point}.joblib")
    clf = pipe.named_steps["clf"]
    info = {"model": model, "point": point, "train_year": TRAIN_YEAR, "n_rows": int(len(df)), "seed": SEED,
            "params": params, "features": cat + num, "fit_seconds": time.time() - t0,
            "convergence_warnings": int(n_warn),
            "n_iter": int(np.ravel(clf.n_iter_)[0]) if hasattr(clf, "n_iter_") else None,
            "train_delay_rate": float(df["y"].mean())}
    json.dump(info, open(RESULTS / f"refit_{model}_{point}.json", "w"), indent=1)
    print(json.dumps(info), flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--point", nargs="*", default=MAIN_POINTS)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    for point in args.point:
        refit_one(args.model, point, args.n_jobs)


if __name__ == "__main__":
    main()
