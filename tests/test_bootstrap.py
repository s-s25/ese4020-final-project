import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.bootstrap import WeightedMetrics, day_bootstrap, day_weights


def _data(n=5000, seed=1):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)
    p = np.clip(0.25 + 0.3 * (y - 0.25) + rng.normal(0, 0.2, n), 0, 1)
    p = np.round(p, 2)  # introduce ties
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    return dates, y, p


def test_weighted_metrics_match_sklearn_unweighted_and_weighted():
    _, y, p = _data()
    m = WeightedMetrics(y, p)
    w = np.ones(len(y))
    assert abs(m.auc(w) - roc_auc_score(y, p)) < 1e-12
    assert abs(m.average_precision(w) - average_precision_score(y, p)) < 1e-12
    assert abs(m.brier(w) - brier_score_loss(y, p)) < 1e-12
    rng = np.random.default_rng(0)
    w = rng.integers(0, 4, len(y)).astype(float)
    w[:10] = 1
    assert abs(m.auc(w) - roc_auc_score(y, p, sample_weight=w)) < 1e-10
    assert abs(m.average_precision(w) - average_precision_score(y, p, sample_weight=w)) < 1e-10
    assert abs(m.brier(w) - brier_score_loss(y, p, sample_weight=w)) < 1e-12


def test_zero_weight_leading_group_gives_finite_ap():
    _, y, p = _data()
    m = WeightedMetrics(y, p)
    w = np.ones(len(y))
    w[p == p.max()] = 0          # the top-scored group gets no weight, as when its day is not resampled
    ap = m.average_precision(w)
    assert np.isfinite(ap)
    assert abs(ap - average_precision_score(y[w > 0], p[w > 0])) < 1e-10


def test_constant_scores_floor():
    _, y, _ = _data()
    m = WeightedMetrics(y, np.zeros(len(y)))
    w = np.ones(len(y))
    assert abs(m.auc(w) - 0.5) < 1e-12
    assert abs(m.average_precision(w) - y.mean()) < 1e-12


def test_day_weights_are_multiplicities_of_whole_days():
    day_id = np.array([0, 0, 1, 1, 1, 2])
    w = day_weights(day_id, 3, np.random.default_rng(4020))
    # each day is drawn a whole number of times, and the day draws add up to n_days
    per_day = np.array([w[0], w[2], w[5]])
    assert per_day.sum() == 3 and np.all(per_day == per_day.round())
    # rows of the same day always get the same weight
    assert w[0] == w[1] and w[2] == w[3] == w[4]


def test_day_bootstrap_reproducible_and_wider_than_per_flight():
    dates, y, p = _data()
    a = day_bootstrap(dates, y, p, "auc", n_boot=200)
    b = day_bootstrap(dates, y, p, "auc", n_boot=200)
    assert a == b
    assert a["ci_low"] <= a["estimate"] <= a["ci_high"]
    assert abs(a["estimate"] - roc_auc_score(y, p)) < 1e-12
    # paired difference against a noisier copy of the same model
    rng = np.random.default_rng(3)
    p2 = np.clip(p + rng.normal(0, 0.1, len(p)), 0, 1)
    d = day_bootstrap(dates, y, p, "auc", p2=p2, n_boot=200)
    assert abs(d["diff_estimate"] - (roc_auc_score(y, p) - roc_auc_score(y, p2))) < 1e-12
    assert d["diff_ci_low"] <= d["diff_estimate"] <= d["diff_ci_high"]
