"""Model definitions shared by tuning (src.tune_trees), the refit on all of 2024 (src.refit) and the single
2025 pass (src.test_pass), so every stage builds exactly the same pipeline.

Inputs are the same columns for every model (src.baseline_week_out.POINTS). Preprocessing is part of each
pipeline, so it is fit on the training rows only:
  logistic  one-hot categoricals; numeric: median imputation then standardization (the baseline as run)
  hgb, rf   categoricals as ordinal codes (vocabulary from the training rows; an unseen category is -1,
            which histogram boosting treats as missing); numeric: median imputation. All models get the
            same imputed values, so no tree can route "missing" down its own branch: the remaining gaps are
            stale weather reports (no report within 3 h), and in-fold medians are what logistic sees too.

Search spaces: 20 random trials per model (sklearn ParameterSampler, seed 4020), the same 20 configurations at
every prediction point. Logistic keeps its full grid from src.baseline_week_out (11 or 14 settings).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.baseline_week_out import MAX_ITER, make_preprocessor
from src.config import SEED

N_TRIALS = 20
MAIN_POINTS = ["week_out", "morning_of", "two_hours_out_wx"]   # the paper's three prediction points
POINT_LABEL = {"week_out": "Week out", "morning_of": "Morning of", "two_hours_out_wx": "Two hours out"}
MODELS = ["logistic", "rf", "hgb"]
MODEL_LABEL = {"logistic": "Logistic regression", "rf": "Random forest", "hgb": "Gradient boosting"}


class IntLogUniform:
    """Integer drawn log-uniformly from [low, high] (for leaf sizes)."""

    def __init__(self, low: int, high: int):
        self.d = loguniform(low, high)

    def rvs(self, random_state=None, size=None):
        return int(round(float(self.d.rvs(random_state=random_state))))


def IntUniform(low: int, high: int):
    """Integer drawn uniformly from [low, high]."""
    return randint(low, high + 1)


SPACES = {
    # histogram gradient boosting: fixed number of rounds per trial (no early stopping, whose internal
    # validation split would ignore the week grouping)
    "hgb": {"learning_rate": loguniform(0.02, 0.3), "max_iter": IntUniform(100, 500),
            "max_leaf_nodes": IntUniform(15, 127), "min_samples_leaf": IntLogUniform(20, 2000),
            "l2_regularization": loguniform(1e-3, 10.0), "max_features": uniform(0.5, 0.5)},
    # random forest: 200 trees; max_samples is a row count per tree, so the refit on all of 2024 grows
    # trees of the same size as in tuning
    "rf": {"min_samples_leaf": IntLogUniform(10, 500), "max_features": uniform(0.2, 0.4),
           "max_samples": IntUniform(40_000, 200_000), "max_depth": [None, 15, 25]},
}
RF_TREES = 200


def tree_preprocessor(cat: list[str], num: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1,
                               dtype=np.float32), cat),
        ("num", SimpleImputer(strategy="median"), num),
    ], sparse_threshold=0.0)


def make_model(name: str, params: dict, cat: list[str], num: list[str], n_jobs: int = -1) -> Pipeline:
    if name == "logistic":
        return Pipeline([("pre", make_preprocessor(cat, num)),
                         ("clf", LogisticRegression(penalty=params["penalty"], C=params["C"], solver="saga",
                                                    max_iter=MAX_ITER, random_state=SEED))])
    if name == "hgb":
        clf = HistGradientBoostingClassifier(categorical_features=list(range(len(cat))), early_stopping=False,
                                             random_state=SEED, **params)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=RF_TREES, n_jobs=n_jobs, random_state=SEED, **params)
    else:
        raise ValueError(name)
    return Pipeline([("pre", tree_preprocessor(cat, num)), ("clf", clf)])
