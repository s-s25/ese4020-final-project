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

    def auc_ap(self, w: np.ndarray) -> tuple[float, float]:
        """Both ranking metrics from one pass over the groups (same values as auc() and average_precision())."""
        pos, tot = self._group_sums(w)
        neg = tot - pos
        P, N = pos.sum(), neg.sum()
        auc = float(np.sum(pos * (N - np.cumsum(neg) + 0.5 * neg)) / (P * N))
        tp, n_pred = np.cumsum(pos), np.cumsum(tot)
        precision = np.divide(tp, n_pred, out=np.zeros_like(tp), where=n_pred > 0)
        ap = float(np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * precision))
        return auc, ap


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


def contrast_bootstrap(blocks, y, scores: dict, contrasts: dict, metrics=("auc", "ap"),
                       n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Every model's metric and every linear contrast of them, on the same resampled blocks.

    blocks: one label per row (calendar day for the day-level bootstrap, ISO week for the week-block one);
    scores: name -> predicted scores on the same rows; contrasts: name -> {score name: coefficient}, e.g. the
    difference of gaps {"hgb@two": 1, "logistic@two": -1, "hgb@week": -1, "logistic@week": 1}.
    Each replicate draws the blocks once and scores every model with those weights, so all intervals are
    paired. With one block per day and a two-term contrast this reproduces day_bootstrap(p2=...) exactly
    (same seed, same draws; tests/test_bootstrap.py).
    """
    y = np.asarray(y)
    codes, uniq = pd.factorize(pd.Series(blocks).to_numpy())
    n_blocks = len(uniq)
    wm = {k: WeightedMetrics(y, np.asarray(p)) for k, p in scores.items()}
    ones = np.ones(len(y))
    rng = np.random.default_rng(seed)
    reps = {m: {k: np.empty(n_boot) for k in scores} for m in metrics}
    both = set(metrics) == {"auc", "ap"}
    for b in range(n_boot):
        w = day_weights(codes, n_blocks, rng)
        for k in scores:
            if both:
                reps["auc"][k][b], reps["ap"][k][b] = wm[k].auc_ap(w)
            else:
                for m in metrics:
                    reps[m][k][b] = wm[k].metric(m, w)
    out = {"n_rows": int(len(y)), "n_blocks": int(n_blocks), "n_boot": int(n_boot), "seed": int(seed), "metrics": {}}
    for m in metrics:
        est = {k: wm[k].metric(m, ones) for k in scores}
        res = {"models": {}, "contrasts": {}}
        for k in scores:
            r = reps[m][k]
            res["models"][k] = {"estimate": est[k], "ci_low": float(np.percentile(r, 2.5)),
                                "ci_high": float(np.percentile(r, 97.5)), "boot_sd": float(r.std(ddof=1))}
        for name, coef in contrasts.items():
            r = sum(c * reps[m][k] for k, c in coef.items())
            res["contrasts"][name] = {"terms": coef, "estimate": float(sum(c * est[k] for k, c in coef.items())),
                                      "ci_low": float(np.percentile(r, 2.5)), "ci_high": float(np.percentile(r, 97.5)),
                                      "boot_sd": float(r.std(ddof=1)), "share_above_zero": float((r > 0).mean())}
        out["metrics"][m] = res
    return out
