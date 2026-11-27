"""Shared random-search harness for random forest and gradient boosting (feedback step 1).

Same protocol as the logistic baseline: the fixed 1M-flight 2024 subsample (seed 4020), the same five
GroupKFold folds grouped by calendar week (checked row by row against results/oof_{point}.parquet), and
every learned step fit inside the training folds. Each model gets N_TRIALS = 20 configurations from
src.models.SPACES (ParameterSampler, seed 4020), the same 20 at every point. The trial with the best mean
fold AUC is chosen; its out-of-fold predictions are saved in the same format as the logistic ones.

Outputs: results/trees_{model}_{point}_trials.csv (one row per trial, written as it goes),
         results/trees_{model}_{point}_cv.json, results/oof_{model}_{point}.parquet
Usage:   python -m src.tune_trees --model hgb [--point week_out ...] [--n-jobs 8]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterSampler

from src.baseline_week_out import N_FOLDS, N_SUB, POINTS
from src.config import PROCESSED, RESULTS, SEED, TRAIN_YEAR
from src.models import MAIN_POINTS, N_TRIALS, RF_TREES, SPACES, make_model


def py(v):
    return v.item() if hasattr(v, "item") else v


def configs(model: str, n_trials: int = N_TRIALS) -> list[dict]:
    return [{k: py(v) for k, v in c.items()} for c in ParameterSampler(SPACES[model], n_iter=n_trials, random_state=SEED)]


def tune(model: str, point: str, n_trials: int, n_jobs: int, n_sub: int, suffix: str) -> dict:
    spec = POINTS[point]
    cat, num = spec["cat"], spec["num"]
    features = cat + num
    df = pd.read_parquet(PROCESSED / spec["table"].format(year=TRAIN_YEAR), columns=features + ["y", "FlightDate", "week"])
    sub = df.sample(n=n_sub, random_state=SEED).reset_index(drop=True)
    del df
    y = sub["y"].to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(sub, y, groups=sub["week"]))
    fold_col = np.empty(len(sub), dtype=np.int8)
    for k, (_, va) in enumerate(folds):
        fold_col[va] = k
    if n_sub == N_SUB:  # identical rows and folds to the logistic baseline
        ref = pd.read_parquet(RESULTS / f"oof_{point}.parquet", columns=["y", "FlightDate", "fold"])
        assert (ref["y"].values == y).all() and (ref["FlightDate"].values == sub["FlightDate"].values).all()
        assert (ref["fold"].values == fold_col).all(), "folds differ from the logistic baseline"

    trials, best = [], None
    t_all = time.time()
    for i, params in enumerate(configs(model, n_trials)):
        p = np.full(len(sub), np.nan, dtype=np.float32)
        aucs, secs = [], []
        for k, (tr, va) in enumerate(folds):
            pipe = make_model(model, params, cat, num, n_jobs=n_jobs)
            t0 = time.time()
            pipe.fit(sub.iloc[tr][features], y[tr])
            p[va] = pipe.predict_proba(sub.iloc[va][features])[:, 1]
            secs.append(time.time() - t0)
            aucs.append(roc_auc_score(y[va], p[va]))
        row = {"trial": i, **{f"param_{k}": v for k, v in params.items()}, "mean_auc": float(np.mean(aucs)),
               "sd_auc": float(np.std(aucs, ddof=1)), **{f"auc_fold{k}": a for k, a in enumerate(aucs)},
               "mean_fit_seconds": float(np.mean(secs))}
        trials.append(row)
        pd.DataFrame(trials).to_csv(RESULTS / f"trees_{model}_{point}_trials{suffix}.csv", index=False)
        if best is None or row["mean_auc"] > best[0]["mean_auc"]:
            best = (row, params, p.copy())
        print(f"{model} {point} trial {i:2d}: AUC {row['mean_auc']:.4f} (sd {row['sd_auc']:.4f}) "
              f"{row['mean_fit_seconds']:.0f}s/fit  best {best[0]['mean_auc']:.4f}  {params}", flush=True)

    row, params, p = best
    assert not np.isnan(p).any()
    tab = pd.DataFrame(trials).sort_values("mean_auc", ascending=False)
    oof = pd.DataFrame({"FlightDate": sub["FlightDate"], "week": sub["week"], "y": y, "p": p, "fold": fold_col})
    oof.to_parquet(RESULTS / f"oof_{model}_{point}{suffix}.parquet", index=False)
    se = row["sd_auc"] / np.sqrt(N_FOLDS)
    info = {"model": model, "point": point, "train_year": TRAIN_YEAR, "seed": SEED, "n_subsample": int(len(sub)),
            "n_folds": N_FOLDS, "group": "ISO calendar week", "n_trials": n_trials, "features": features,
            "n_inputs": len(features), "space": {k: repr(v) for k, v in SPACES[model].items()},
            "rf_trees": RF_TREES if model == "rf" else None, "wall_seconds": time.time() - t_all,
            "chosen": {"trial": int(row["trial"]), "params": params, "cv_mean_auc": row["mean_auc"],
                       "cv_sd_auc": row["sd_auc"], "cv_se_auc": float(se),
                       "cv_fold_aucs": [row[f"auc_fold{k}"] for k in range(N_FOLDS)]},
            "gap_best_minus_second_auc": float(tab["mean_auc"].iloc[0] - tab["mean_auc"].iloc[1]),
            "gap_best_minus_worst_auc": float(tab["mean_auc"].iloc[0] - tab["mean_auc"].iloc[-1]),
            "n_trials_within_one_se_of_best": int((tab["mean_auc"] >= row["mean_auc"] - se).sum()),
            "oof_auc": float(roc_auc_score(y, p))}
    json.dump(info, open(RESULTS / f"trees_{model}_{point}_cv{suffix}.json", "w"), indent=1)
    print(f"DONE {model} {point}: trial {row['trial']} AUC {row['mean_auc']:.4f} in {info['wall_seconds']:.0f}s", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SPACES), required=True)
    ap.add_argument("--point", nargs="*", default=MAIN_POINTS)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--n-sub", type=int, default=N_SUB, help="smaller only for smoke tests")
    ap.add_argument("--suffix", default="", help="output-name suffix (smoke tests)")
    args = ap.parse_args()
    for point in args.point:
        tune(args.model, point, args.n_trials, args.n_jobs, args.n_sub, args.suffix)


if __name__ == "__main__":
    main()
