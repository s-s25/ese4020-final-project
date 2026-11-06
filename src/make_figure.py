"""baseline.png: out-of-fold 2024 ROC AUC by prediction point with 95% day-level bootstrap
intervals, logistic regression points plus the route-and-hour floor (dashed). Reads only
results/*.json written by the pipeline."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ROOT, RESULTS

POINTS = ["week_out", "morning_of", "two_hours_out"]
LABELS = {"week_out": "Week out\n(schedule)", "morning_of": "Morning of\n(+ weather)",
          "two_hours_out": "Two hours out\n(+ inbound aircraft)"}
BLUE, GRAY, INK, MUTED = "#2a78d6", "#52514e", "#0b0b0b", "#9a9890"


def main() -> None:
    res = {}
    for pt in POINTS:
        f = RESULTS / f"baseline_{pt}.json"
        if f.exists():
            res[pt] = json.load(open(f))
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    xs = list(range(len(POINTS)))
    # route-and-hour floor from the week-out run (same OOF rows)
    fl = res["week_out"]["day_bootstrap"]["floor_route_hour"]["auc"]
    ax.axhline(fl["estimate"], ls="--", lw=1.5, color=GRAY, zorder=1)
    ax.axhspan(fl["ci_low"], fl["ci_high"], color=GRAY, alpha=0.12, lw=0, zorder=0)
    ax.text(xs[-1] + 0.38, fl["estimate"], "route-and-hour\nfloor (95% CI band)", va="center", ha="left",
            fontsize=8, color=GRAY)
    done = [pt for pt in POINTS if pt in res]
    est = [res[pt]["day_bootstrap"]["logistic_week_out" if pt == "week_out" else "logistic"]["auc"] for pt in done]
    y = [e["estimate"] for e in est]
    lo = [e["estimate"] - e["ci_low"] for e in est]
    hi = [e["ci_high"] - e["estimate"] for e in est]
    xd = [POINTS.index(pt) for pt in done]
    ax.errorbar(xd, y, yerr=[lo, hi], fmt="o", ms=7, lw=2, capsize=5, color=BLUE,
                markeredgecolor="white", markeredgewidth=1, zorder=3, label="logistic regression (ridge/lasso)")
    for x_, y_, e in zip(xd, y, est):
        ax.annotate(f"{y_:.3f}\n[{e['ci_low']:.3f}, {e['ci_high']:.3f}]", (x_, y_), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    for pt in POINTS:
        if pt not in res:
            ax.annotate("not yet run", (POINTS.index(pt), fl["estimate"]), xytext=(0, 18),
                        textcoords="offset points", ha="center", fontsize=8, color=MUTED, style="italic")
    ax.set_xticks(xs, [LABELS[p] for p in POINTS])
    ax.set_xlim(-0.5, len(POINTS) - 0.5 + 0.9)
    ax.set_ylabel("Out-of-fold ROC AUC (2024, 5 week-grouped folds)")
    ax.set_xlabel("Prediction point")
    ax.set_title("Arrival delay 15+ min, Core 30 routes: 2024 out-of-fold AUC\n(95% day-level bootstrap intervals; 2025 test set untouched)",
                 fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "baseline.png", dpi=150)
    print("wrote baseline.png")


if __name__ == "__main__":
    main()
