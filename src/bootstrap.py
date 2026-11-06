"""Day-level bootstrap for classification metrics.

The unit of resampling is the calendar day: flights on the same day share weather and cascading
delays, so a per-flight bootstrap would be far too narrow. Resampling a day d times gives every
flight on that day weight d, so each replicate is a *weighted* metric. The weighted AUC, average
precision and Brier score are computed from one global sort, which makes 1,000 replicates on a
million rows take seconds rather than an hour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 4020
N_BOOT = 1000


class WeightedMetrics:
    """Weighted ROC AUC / average precision / Brier score on fixed (y, p) with varying weights.

    Definitions match sklearn's unweighted roc_auc_score, average_precision_score and
    brier_score_loss when all weights are 1 (tested in tests/test_bootstrap.py)."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        self.y = np.asarray(y, dtype=np.float64)
        self.p = np.asarray(p, dtype=np.float64)
        order = np.argsort(-self.p, kind="stable")        # descending score
        self.order = order
        ps = self.p[order]
        new_group = np.r_[True, ps[1:] != ps[:-1]]         # ties share a group (threshold)
        self.gid = np.cumsum(new_group) - 1                # group id per sorted row
        self.n_groups = int(self.gid[-1] + 1)
        self.y_sorted = self.y[order]

    def _group_sums(self, w: np.ndarray):
        ws = w[self.order]
        pos = np.bincount(self.gid, weights=ws * self.y_sorted, minlength=self.n_groups)
        tot = np.bincount(self.gid, weights=ws, minlength=self.n_groups)
        return pos, tot

    def auc(self, w: np.ndarray) -> float:
        pos, tot = self._group_sums(w)
        neg = tot - pos
        P, N = pos.sum(), neg.sum()
        # thresholds descend: negatives scored strictly lower than a positive, plus half of ties
        neg_below = N - np.cumsum(neg)                     # negatives in later (lower-score) groups
        return float(np.sum(pos * (neg_below + 0.5 * neg)) / (P * N))

    def average_precision(self, w: np.ndarray) -> float:
        pos, tot = self._group_sums(w)
        tp = np.cumsum(pos)
        n_pred = np.cumsum(tot)
        precision = np.divide(tp, n_pred, out=np.zeros_like(tp), where=n_pred > 0)  # unsampled groups
        recall = tp / tp[-1]
        d_recall = np.diff(np.r_[0.0, recall])
        return float(np.sum(d_recall * precision))

    def brier(self, w: np.ndarray) -> float:
        return float(np.sum(w * (self.p - self.y) ** 2) / np.sum(w))

    def metric(self, name: str, w: np.ndarray) -> float:
        return {"auc": self.auc, "ap": self.average_precision, "brier": self.brier}[name](w)


def day_weights(day_id: np.ndarray, n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Resample whole days with replacement; return per-row multiplicity weights."""
    draws = rng.integers(0, n_days, n_days)
    counts = np.bincount(draws, minlength=n_days).astype(np.float64)
    return counts[day_id]


def row_weights(n: int, rng: np.random.Generator) -> np.ndarray:
    """Naive per-flight bootstrap weights (for comparison only)."""
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


def day_bootstrap(dates, y, p, metric: str = "auc", p2=None, n_boot: int = N_BOOT, seed: int = SEED,
                  unit: str = "day") -> dict:
    """Point estimate and 95% percentile interval for `metric` of (y, p), resampling whole days.

    If p2 (a second model's scores on the same rows) is given, also returns the paired interval for
    metric(p) - metric(p2): both models are scored on the same resampled days in every replicate.
    unit="flight" gives the naive per-flight bootstrap instead (only for showing it is too narrow).
    """
    y = np.asarray(y); p = np.asarray(p)
    day_codes, days = pd.factorize(pd.to_datetime(pd.Series(dates)).dt.normalize())
    n_days = len(days)
    m1 = WeightedMetrics(y, p)
    m2 = WeightedMetrics(y, np.asarray(p2)) if p2 is not None else None
    ones = np.ones(len(y))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    diffs = np.empty(n_boot) if m2 is not None else None
    for b in range(n_boot):
        w = day_weights(day_codes, n_days, rng) if unit == "day" else row_weights(len(y), rng)
        stats[b] = m1.metric(metric, w)
        if m2 is not None:
            diffs[b] = stats[b] - m2.metric(metric, w)
    out = {
        "metric": metric, "unit": unit, "n_rows": int(len(y)), "n_days": int(n_days),
        "n_boot": int(n_boot), "seed": int(seed),
        "estimate": m1.metric(metric, ones),
        "ci_low": float(np.percentile(stats, 2.5)), "ci_high": float(np.percentile(stats, 97.5)),
        "boot_sd": float(stats.std(ddof=1)),
    }
    if m2 is not None:
        out["estimate_2"] = m2.metric(metric, ones)
        out["diff_estimate"] = out["estimate"] - out["estimate_2"]
        out["diff_ci_low"] = float(np.percentile(diffs, 2.5))
        out["diff_ci_high"] = float(np.percentile(diffs, 97.5))
        out["diff_boot_sd"] = float(diffs.std(ddof=1))
    return out
