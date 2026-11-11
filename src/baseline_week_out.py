"""Logistic baseline on the fixed 1-million-flight 2024 subsample, at one prediction point.

5-fold GroupKFold grouped by calendar week. Everything learned from data (one-hot vocabularies,
Distance scaling, route-and-hour rates for the floor) is fit on the training folds only.

Outputs (week_out): results/cv_grid.csv, results/oof_week_out.parquet, results/baseline_week_out_cv.json
Other points get the suffix _{point} on cv_grid and the same oof/cv names with that point.
Usage:  python -m src.baseline_week_out [--point week_out|two_hours_out] [--time-only] [--n-sub N] [--n-jobs J]
"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED, RESULTS, SEED, TRAIN_YEAR
from src.weather import WX_COLS

CAT = ["Reporting_Airline", "Origin", "Dest", "dep_hour", "DayOfWeek", "Month"]
NUM = ["Distance"]
POINTS = {
    "week_out": {"table": "bts_core30_{year}.parquet", "cat": CAT, "num": NUM},
    "two_hours_out": {"table": "feat_two_hours_out_{year}.parquet", "cat": CAT + ["inbound_status"],
                      "num": NUM + ["turn_sched_min", "inbound_delay_so_far_min", "inbound_known"]},
    # proposal definitions: morning of = week out + 12 weather inputs (19); two hours out = BTS
    # inbound inputs + weather refreshed at T-2h (23). Built by src.weather.
    "morning_of": {"table": "feat_morning_of_{year}.parquet", "cat": CAT, "num": NUM + WX_COLS},
    "two_hours_out_wx": {"table": "feat_two_hours_out_wx_{year}.parquet", "cat": CAT + ["inbound_status"],
                         "num": NUM + ["turn_sched_min", "inbound_delay_so_far_min", "inbound_known"] + WX_COLS},
}
N_FOLDS = 5
N_SUB = 1_000_000
C_GRID = np.logspace(-4, 2, 7)
PENALTIES = ["l2", "l1"]
MAX_ITER = 2000
# --fast-grid: drop lasso C <= 0.01. In the week-out grid those 3 settings never converged in 2000
# saga iterations (all 10 warnings), took ~27 min per fit, and scored far below the best.


def make_preprocessor(cat=CAT, num=NUM) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), cat),
        # median imputation (weather feed gaps) is fit on the training fold, like the scaler;
        # a no-op for columns without missing values, so week-out results are unchanged
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ], sparse_threshold=1.0)


def route_hour_floor(train: pd.DataFrame, val: pd.DataFrame) -> np.ndarray:
    """Training-fold delay rate of the flight's (Origin, Dest, dep_hour); overall training rate
    for route-hours never seen in training."""
    key = ["Origin", "Dest", "dep_hour"]
    rates = train.groupby(key, observed=True)["y"].mean().rename("p_rh").reset_index()
    out = val[key].merge(rates, on=key, how="left")["p_rh"].to_numpy()
    return np.where(np.isnan(out), train["y"].mean(), out)


def fit_one(Xtr, ytr, Xva, penalty: str, C: float) -> dict:
    clf = LogisticRegression(penalty=penalty, C=C, solver="saga", max_iter=MAX_ITER, random_state=SEED)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Xtr, ytr)
        n_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return {"penalty": penalty, "C": C, "p": clf.predict_proba(Xva)[:, 1].astype(np.float32),
            "fit_seconds": time.time() - t0, "n_iter": int(np.ravel(clf.n_iter_)[0]),
            "convergence_warning": n_warn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-only", action="store_true", help="time one fit on one fold and exit")
    ap.add_argument("--n-sub", type=int, default=N_SUB)
    ap.add_argument("--n-jobs", type=int, default=7)
    ap.add_argument("--point", choices=list(POINTS), default="week_out")
    ap.add_argument("--fast-grid", action="store_true", help="skip lasso with C <= 0.01 (see above)")
    args = ap.parse_args()
    spec = POINTS[args.point]
    cat, num = spec["cat"], spec["num"]
    features = cat + num
    suffix = "" if args.point == "week_out" else f"_{args.point}"

    df = pd.read_parquet(PROCESSED / spec["table"].format(year=TRAIN_YEAR),
                         columns=features + ["y", "FlightDate", "week"])
    sub = df.sample(n=args.n_sub, random_state=SEED).reset_index(drop=True)
    del df
    print(f"subsample: {len(sub):,} rows, seed {SEED}, delay rate {sub['y'].mean():.4f}", flush=True)

    gkf = GroupKFold(n_splits=N_FOLDS)  # deterministic group assignment (no shuffle)
    folds = list(gkf.split(sub, sub["y"], groups=sub["week"]))
    fold_info = []
    prepped = []
    for k, (tr, va) in enumerate(folds):
        pre = make_preprocessor(cat, num).fit(sub.iloc[tr])  # fit on the training fold only
        Xtr, Xva = pre.transform(sub.iloc[tr]), pre.transform(sub.iloc[va])
        prepped.append((Xtr, sub["y"].to_numpy()[tr], Xva))
        wk_tr, wk_va = set(sub["week"].iloc[tr]), set(sub["week"].iloc[va])
        assert not (wk_tr & wk_va), "a week is split across folds"
        fold_info.append({"fold": k, "n_train": int(len(tr)), "n_val": int(len(va)),
                          "n_weeks_val": len(wk_va), "n_features": int(Xtr.shape[1])})
        print(f"fold {k}: train {len(tr):,} val {len(va):,} weeks_val {len(wk_va)} features {Xtr.shape[1]}", flush=True)

    if args.time_only:
        for pen, C in [("l2", 1.0), ("l1", 1.0), ("l1", 100.0)]:
            r = fit_one(prepped[0][0], prepped[0][1], prepped[0][2], pen, C)
            auc = roc_auc_score(sub["y"].to_numpy()[folds[0][1]], r["p"])
            print(f"timing fold0 {pen} C={C}: {r['fit_seconds']:.1f}s, n_iter {r['n_iter']}, "
                  f"warn {r['convergence_warning']}, AUC {auc:.4f}", flush=True)
        return

    t0 = time.time()
    settings = [(pen, C) for pen in PENALTIES for C in C_GRID if not (args.fast_grid and pen == "l1" and C <= 0.01 + 1e-12)]
    tasks = [(k, pen, C) for pen, C in settings for k in range(N_FOLDS)]
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(fit_one)(prepped[k][0], prepped[k][1], prepped[k][2], pen, C) for k, pen, C in tasks)
    grid_seconds = time.time() - t0
    y = sub["y"].to_numpy()

    rows, oof_by_setting = [], {}
    for (k, pen, C), r in zip(tasks, results):
        auc = roc_auc_score(y[folds[k][1]], r["p"])
        rows.append({"penalty": pen, "C": C, "fold": k, "auc": auc, "fit_seconds": r["fit_seconds"],
                     "n_iter": r["n_iter"], "convergence_warning": r["convergence_warning"]})
        oof_by_setting.setdefault((pen, C), np.full(len(sub), np.nan, dtype=np.float32))[folds[k][1]] = r["p"]
    per_fold = pd.DataFrame(rows)
    grid = (per_fold.groupby(["penalty", "C"])
            .agg(mean_auc=("auc", "mean"), sd_auc=("auc", "std"), n_folds=("auc", "size"),
                 min_auc=("auc", "min"), max_auc=("auc", "max"), mean_fit_seconds=("fit_seconds", "mean"),
                 mean_n_iter=("n_iter", "mean"), convergence_warnings=("convergence_warning", "sum"))
            .reset_index())
    grid["se_auc"] = grid["sd_auc"] / np.sqrt(grid["n_folds"])
    for k in range(N_FOLDS):
        grid[f"auc_fold{k}"] = grid.apply(
            lambda r: per_fold[(per_fold.penalty == r.penalty) & (per_fold.C == r.C) & (per_fold.fold == k)]["auc"].iloc[0], axis=1)
    grid = grid.sort_values("mean_auc", ascending=False).reset_index(drop=True)
    grid.to_csv(RESULTS / f"cv_grid{suffix}.csv", index=False)
    print(grid[["penalty", "C", "mean_auc", "sd_auc", "se_auc", "convergence_warnings", "mean_fit_seconds"]].to_string(), flush=True)

    best = grid.iloc[0]
    best_pen, best_C = best["penalty"], float(best["C"])
    p = oof_by_setting[(best_pen, best_C)]
    assert not np.isnan(p).any()

    # floors on the same out-of-fold basis
    p_rh = np.full(len(sub), np.nan)
    for k, (tr, va) in enumerate(folds):
        p_rh[va] = route_hour_floor(sub.iloc[tr], sub.iloc[va])
    p_ontime = np.zeros(len(sub), dtype=np.float32)

    oof = pd.DataFrame({"FlightDate": sub["FlightDate"], "week": sub["week"], "y": y, "p": p,
                        "p_floor_route_hour": p_rh.astype(np.float32), "p_floor_ontime": p_ontime})
    fold_col = np.empty(len(sub), dtype=np.int8)
    for k, (_, va) in enumerate(folds):
        fold_col[va] = k
    oof["fold"] = fold_col
    oof.to_parquet(RESULTS / f"oof_{args.point}.parquet", index=False)

    def scores(pp):
        return {"auc": float(roc_auc_score(y, pp)), "ap": float(average_precision_score(y, pp)),
                "brier": float(brier_score_loss(y, pp))}

    top = grid.head(3)
    info = {
        "train_year": TRAIN_YEAR, "seed": SEED, "n_subsample": int(len(sub)),
        "subsample_delay_rate": float(y.mean()), "n_folds": N_FOLDS, "group": "ISO calendar week",
        "cv_splitter": "sklearn GroupKFold(n_splits=5), shuffle=False (deterministic)",
        "point": args.point, "folds": fold_info, "features": features, "n_inputs": len(features),
        "grid": {"penalty": PENALTIES, "C": [float(c) for c in C_GRID], "n_settings": len(settings),
                 "fast_grid_dropped_lasso_C_le_0.01": bool(args.fast_grid)},
        "solver": "saga", "max_iter": MAX_ITER, "grid_wall_seconds": grid_seconds, "n_jobs": args.n_jobs,
        "total_convergence_warnings": int(grid["convergence_warnings"].sum()),
        "chosen": {"penalty": best_pen, "C": best_C, "cv_mean_auc": float(best["mean_auc"]),
                   "cv_sd_auc": float(best["sd_auc"]), "cv_se_auc": float(best["se_auc"]),
                   "cv_fold_aucs": [float(best[f"auc_fold{k}"]) for k in range(N_FOLDS)]},
        "top3_settings": top[["penalty", "C", "mean_auc"]].to_dict("records"),
        "gap_best_minus_second_auc": float(grid.iloc[0]["mean_auc"] - grid.iloc[1]["mean_auc"]),
        "gap_best_minus_worst_auc": float(grid.iloc[0]["mean_auc"] - grid.iloc[-1]["mean_auc"]),
        "n_settings_within_one_se_of_best": int((grid["mean_auc"] >= best["mean_auc"] - best["se_auc"]).sum()),
        "oof_metrics": {"logistic": scores(p), "floor_route_hour": scores(p_rh),
                        "floor_always_on_time": scores(p_ontime)},
        "floor_route_hour_unseen_share": float(np.mean([
            (~sub.iloc[va].set_index(["Origin", "Dest", "dep_hour"]).index.isin(
                sub.iloc[tr].set_index(["Origin", "Dest", "dep_hour"]).index)).mean() for tr, va in folds])),
    }
    with open(RESULTS / f"baseline_{args.point}_cv.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info["chosen"], indent=1)); print(json.dumps(info["oof_metrics"], indent=1))
    print(f"DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
