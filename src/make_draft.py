"""Every number, table and figure in paper/draft.tex, from results/*.json only.

  paper/gen/draft_numbers.tex   one \\newcommand per number quoted in the text
  paper/gen/table_results.tex   AUC and AP, 3 models x 3 points + floor (2025 test, day-level 95% intervals)
  paper/gen/table_gaps.tex      paired gaps (information, flexibility, difference of gaps): 2025 day and
                                week blocks, 2024 out-of-fold
  paper/gen/table_cv.tex        2024 out-of-fold AUC for all models (appendix)
  paper/gen/key_figure.pdf      the key figure (also figures/key_figure.pdf/.png); key_figure_cv.pdf for 2024
Missing 2025 results (before the test pass) print as "--" so the layout can be checked early.
Usage: python -m src.make_draft
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.bootstrap import N_BOOT
from src.config import RESULTS, ROOT
from src.evaluate import contrasts
from src.models import MAIN_POINTS, MODELS

GEN, FIG = ROOT / "paper" / "gen", ROOT / "figures"
# categorical slots 1-3 of the validated default palette (dataviz skill), marker shape as second channel
COLOR = {"logistic": "#2a78d6", "rf": "#eb6834", "hgb": "#1baf7a"}
MARKER = {"logistic": "o", "rf": "s", "hgb": "^"}
NAME = {"logistic": "Logistic regression", "rf": "Random forest", "hgb": "Gradient boosting"}
GRAY, INK, MUTED, GRID = "#52514e", "#0b0b0b", "#6b6a64", "#e6e5e1"
MT = {"logistic": "Log", "rf": "RF", "hgb": "HGB"}
PT = {"week_out": "Week", "morning_of": "Morning", "two_hours_out_wx": "Two"}
SHORT = {"week_out": "week", "morning_of": "morning", "two_hours_out_wx": "two"}
XLAB = ["Week out\n(schedule)", "Morning of\n(+ weather)", "Two hours out\n(+ inbound aircraft)"]
DASH = "--"


def load(name):
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else None


def f3(x):
    return DASH if x is None else f"{x:.3f}"


def s3(x):
    if x is None:
        return DASH
    if abs(x) < 0.0005:  # rounds to zero: no sign
        return "0.000"
    return f"{x:+.3f}".replace("-", "$-$")


def pct(x, nd=1):
    return DASH if x is None else f"{100 * x:.{nd}f}\\%"


def n(x):
    return f"{int(x):,}".replace(",", "{,}")


def ci_cell(est, lo, hi, signed=False):
    f = s3 if signed else f3
    return f"\\ci{{{f(est)}}}{{{f(lo)}}}{{{f(hi)}}}"


def cname(c: str) -> str:
    """contrast key -> macro-safe name"""
    if c.startswith("floor:"):
        return "FloorGap" + MT[c.split(":")[1].split("@")[0]]
    kind, a, b = c.split(":")
    if kind == "info":
        return "Info" + MT[a] + "".join(w.capitalize() for w in b.split("-"))
    if kind == "flex":
        x, y = b.split("-")
        return "Flex" + a.capitalize() + MT.get(x, x) + MT.get(y, y)
    if kind == "dog":
        return "Dog" + MT[a] + b.split("-")[0].capitalize()
    return "FloorGap"


def run(cmp, name):
    return None if cmp is None else cmp["runs"][name]


def get(r, metric, kind, k):
    if r is None:
        return {"estimate": None, "ci_low": None, "ci_high": None}
    return r["metrics"][metric][kind][k]


def macros_for(M, r, tag):
    """tag e.g. Test, CV, TestWk, TestMatched"""
    for metric, mt in (("auc", "AUC"), ("ap", "AP")):
        keys = ["floor"] + [f"{m}@{SHORT[p]}" for m in MODELS for p in MAIN_POINTS]
        for k in keys:
            x = get(r, metric, "models", k)
            nm = "Floor" if k == "floor" else MT[k.split("@")[0]] + PT[[p for p in MAIN_POINTS if SHORT[p] == k.split("@")[1]][0]]
            M[f"{mt}{tag}{nm}"] = f3(x["estimate"])
            M[f"{mt}{tag}{nm}Lo"] = f3(x["ci_low"])
            M[f"{mt}{tag}{nm}Hi"] = f3(x["ci_high"])
        con = r["metrics"][metric]["contrasts"] if r is not None else {c: {"estimate": None, "ci_low": None, "ci_high": None} for c in contrasts()}
        if True:
            for c, x in con.items():
                nm = cname(c)
                M[f"G{mt}{tag}{nm}"] = s3(x["estimate"])
                M[f"G{mt}{tag}{nm}Lo"] = s3(x["ci_low"])
                M[f"G{mt}{tag}{nm}Hi"] = s3(x["ci_high"])


def results_table(r, path, year_note):
    lines = ["\\begin{tabular}{@{}lccc@{\\hskip 14pt}ccc@{}}", "\\toprule",
             " & \\multicolumn{3}{c}{ROC AUC} & \\multicolumn{3}{c}{Average precision} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
             "Model & Week out & Morning of & Two hours out & Week out & Morning of & Two hours out \\\\", "\\midrule"]
    fa, fp = get(r, "auc", "models", "floor"), get(r, "ap", "models", "floor")
    lines.append("Route-and-hour floor & \\multicolumn{3}{c}{" + ci_cell(fa["estimate"], fa["ci_low"], fa["ci_high"]).replace("\\ci", "\\cione")
                 + "} & \\multicolumn{3}{c}{" + ci_cell(fp["estimate"], fp["ci_low"], fp["ci_high"]).replace("\\ci", "\\cione") + "} \\\\[3pt]")
    for m in MODELS:
        cells = []
        for metric in ("auc", "ap"):
            for p in MAIN_POINTS:
                x = get(r, metric, "models", f"{m}@{SHORT[p]}")
                cells.append(ci_cell(x["estimate"], x["ci_low"], x["ci_high"]))
        lines.append(NAME[m] + " & " + " & ".join(cells) + " \\\\[3pt]")
    lines[-1] = lines[-1].replace("\\\\[3pt]", "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write(f"% generated by src/make_draft.py ({year_note}) -- do not edit\n" + "\n".join(lines) + "\n")


GAP_ROWS = [
    ("\\emph{Information} (later point $-$ earlier, same model)", None),
    ("Logistic: two hours out $-$ week out", "info:logistic:two-week"),
    ("Boosting: two hours out $-$ week out", "info:hgb:two-week"),
    ("Forest: two hours out $-$ week out", "info:rf:two-week"),
    ("Logistic: morning of $-$ week out", "info:logistic:morning-week"),
    ("Boosting: morning of $-$ week out", "info:hgb:morning-week"),
    ("\\emph{Flexibility} (model $-$ logistic, same point)", None),
    ("Boosting, week out", "flex:week:hgb-logistic"),
    ("Boosting, morning of", "flex:morning:hgb-logistic"),
    ("Boosting, two hours out", "flex:two:hgb-logistic"),
    ("Forest, two hours out", "flex:two:rf-logistic"),
    ("Boosting $-$ forest, two hours out", "flex:two:hgb-rf"),
    ("\\emph{Difference of gaps} (lead at later point $-$ lead at week out)", None),
    ("Boosting: two hours out vs.\\ week out", "dog:hgb:two-week"),
    ("Boosting: morning of vs.\\ week out", "dog:hgb:morning-week"),
    ("Forest: two hours out vs.\\ week out", "dog:rf:two-week"),
]


def gaps_table(test, cv, path):
    day, wk, cvd = run(test, "day"), run(test, "week"), run(cv, "day")
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule",
             "AUC gap & \\stack{2025 test\\\\day blocks} & \\stack{2025 test\\\\week blocks} & \\stack{2024 out of fold\\\\day blocks} \\\\",
             "\\midrule"]
    for label, c in GAP_ROWS:
        if c is None:
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{label}}} \\\\")
            continue
        cells = []
        for r in (day, wk, cvd):
            x = get(r, "auc", "contrasts", c) if r is not None else {"estimate": None, "ci_low": None, "ci_high": None}
            cells.append(DASH if x["estimate"] is None else f"{s3(x['estimate'])} [{s3(x['ci_low'])}, {s3(x['ci_high'])}]")
        lines.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("% generated by src/make_draft.py -- do not edit\n" + "\n".join(lines) + "\n")


def handle(m, label=None):
    return Line2D([0], [0], color=COLOR[m], lw=2, marker=MARKER[m], ms=6, markeredgecolor="white",
                  markeredgewidth=1.0, label=label or NAME[m])


def figure(r, path_stem, ylabel, year):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw={"width_ratios": [1.25, 1]})
    xs = [0, 1, 2]
    dodge = {"logistic": -0.12, "rf": 0.0, "hgb": 0.12}
    fl = get(r, "auc", "models", "floor")
    if fl["estimate"] is not None:
        a1.axhline(fl["estimate"], ls="--", lw=1.2, color=GRAY, zorder=1)
        a1.axhspan(fl["ci_low"], fl["ci_high"], color=GRAY, alpha=0.12, lw=0, zorder=0)
        a1.annotate("route-and-hour floor", (2.45, fl["estimate"]), xytext=(0, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=7, color=MUTED)
    for m in MODELS:
        pts = [get(r, "auc", "models", f"{m}@{SHORT[p]}") for p in MAIN_POINTS]
        if pts[0]["estimate"] is None:
            continue
        x = [v + dodge[m] for v in xs]
        y = [p["estimate"] for p in pts]
        err = [[p["estimate"] - p["ci_low"] for p in pts], [p["ci_high"] - p["estimate"] for p in pts]]
        a1.plot(x, y, color=COLOR[m], lw=2, zorder=2)
        a1.errorbar(x, y, yerr=err, fmt=MARKER[m], ms=6.5, lw=1.5, capsize=2.5, color=COLOR[m], markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3, label=NAME[m])
        # value labels at two hours out, nudged apart vertically (boosting and forest sit close together)
        a1.annotate(f"{y[2]:.3f}", (x[2], y[2]), xytext=(8, {"logistic": 0, "rf": -5, "hgb": 5}[m]),
                    textcoords="offset points", ha="left", va="center", fontsize=7, color=INK)
    a1.set_xticks(xs, XLAB, fontsize=7.5)
    a1.set_xlim(-0.4, 2.62)
    a1.set_ylabel(ylabel, fontsize=8)
    a1.set_title("(a) AUC by prediction point", fontsize=8.5, loc="left", color=INK)
    a1.legend(handles=[handle(m) for m in MODELS], loc="upper left", frameon=False, fontsize=7, handlelength=2.2)

    a2.axhline(0, color=GRAY, lw=1, zorder=1)
    for m, c0 in (("rf", "rf-logistic"), ("hgb", "hgb-logistic")):
        pts = [get(r, "auc", "contrasts", f"flex:{SHORT[p]}:{c0}") for p in MAIN_POINTS] if r is not None else []
        if not pts:
            continue
        x = [v + (0.07 if m == "hgb" else -0.07) for v in xs]
        y = [p["estimate"] for p in pts]
        err = [[p["estimate"] - p["ci_low"] for p in pts], [p["ci_high"] - p["estimate"] for p in pts]]
        a2.plot(x, y, color=COLOR[m], lw=2, zorder=2)
        a2.errorbar(x, y, yerr=err, fmt=MARKER[m], ms=6.5, lw=1.5, capsize=2.5, color=COLOR[m], markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3, label=f"{NAME[m].split()[-1].capitalize()} $-$ logistic")
    if r is not None:
        d = r["metrics"]["auc"]["contrasts"]["dog:hgb:two-week"]
        a2.text(0.03, 0.97, f"Boosting's lead grows by {d['estimate']:+.3f}\n95% interval [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]",
                transform=a2.transAxes, ha="left", va="top", fontsize=7, color=INK)
    a2.set_xticks(xs, ["Week out", "Morning of", "Two hours out"], fontsize=7.5)
    a2.set_xlim(-0.4, 2.4)
    a2.set_ylabel("Paired AUC gap", fontsize=8)
    a2.set_title("(b) Lead over logistic regression", fontsize=8.5, loc="left", color=INK)
    a2.legend(handles=[handle(m, f"{NAME[m].split()[-1].capitalize()} $-$ logistic") for m in ("rf", "hgb")],
              loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=7, handlelength=2.2)
    for ax in (a1, a2):
        ax.tick_params(axis="y", labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(GEN / f"{path_stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{path_stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{path_stem}.png", dpi=200)
    plt.close(fig)


def cv_table(cv, path):
    r = run(cv, "day")
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Model & Week out & Morning of & Two hours out \\\\", "\\midrule"]
    fa = get(r, "auc", "models", "floor")
    lines.append(f"Route-and-hour floor & \\multicolumn{{3}}{{c}}{{{f3(fa['estimate'])} [{f3(fa['ci_low'])}, {f3(fa['ci_high'])}]}} \\\\")
    for m in MODELS:
        cells = []
        for p in MAIN_POINTS:
            x = get(r, "auc", "models", f"{m}@{SHORT[p]}")
            cells.append(f"{f3(x['estimate'])} [{f3(x['ci_low'])}, {f3(x['ci_high'])}]")
        lines.append(NAME[m] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("% generated by src/make_draft.py -- do not edit\n" + "\n".join(lines) + "\n")


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    data, wx, inb, blank = load("data_summary.json"), load("weather_summary.json"), load("inbound_check.json"), load("lcd_blank_check.json")
    cv, test, tp = load("compare_cv.json"), load("compare_test.json"), load("test_pass.json")
    M = {}
    for y, tag in (("2024", "TwentyFour"), ("2025", "TwentyFive")):
        d = data["years"][y]
        M[f"NFull{tag}"] = n(d["n_full_file"])
        M[f"NCore{tag}"] = n(d["n_after_drop"])
        M[f"CancelPct{tag}"] = f"{d['cancelled_pct']:.1f}\\%"
        M[f"DivertPct{tag}"] = f"{d['diverted_pct']:.1f}\\%"
        j = wx["join"][y]
        M[f"WxMissing{tag}"] = pct(j["morning_of"]["share_missing_or_stale"]["wx_o_temp"])
        M[f"WxMissingTwo{tag}"] = pct(j["two_hours_out_wx"]["share_missing_or_stale"]["wx_o_temp"])
        M[f"MorningShape{tag}"] = f"{n(j['morning_of']['table_shape'][0])} $\\times$ {j['morning_of']['table_shape'][1]}"
        M[f"TwoShape{tag}"] = f"{n(j['two_hours_out_wx']['table_shape'][0])} $\\times$ {j['two_hours_out_wx']['table_shape'][1]}"
    M["DelayRateTwentyFour"] = f"{data['years']['2024']['delay_rate_pct']:.1f}\\%"
    M["DelayRateTwentyFive"] = pct(tp["delay_rate"]) if tp else "held out"
    M["NRawCols"] = str(data["years"]["2024"]["raw_columns_per_csv"][0])
    M["MorningIsTwoHrs"] = pct(wx["join"]["2024"]["morning_of"]["share_cutoff_is_two_hours_out"])
    M["MorningMedianAge"] = f"{wx['join']['2024']['morning_of']['median_report_age_min']:.0f}"
    M["TwoMedianAge"] = f"{wx['join']['2024']['two_hours_out_wx']['median_report_age_min']:.0f}"
    M["LcdHourlyRows"] = n(wx["load"]["hourly_table_shape"][0])
    # blank-field rule evidence (src.check_lcd_blanks)
    bp = blank["by_period"]
    M["BlankPrecipBefore"] = pct(bp["before_switch"]["precip_blank"])
    M["BlankPrecipAfter"] = pct(bp["after_switch"]["precip_blank"], 0)
    M["ZeroPrecipBefore"] = pct(bp["before_switch"]["precip_zero"], 0)
    M["ClrBefore"] = pct(bp["before_switch"]["sky_clr"], 0)
    M["SkyBlankBefore"] = pct(bp["before_switch"]["sky_blank"])
    M["SkyBlankAfter"] = pct(bp["after_switch"]["sky_blank"], 0)
    rs = blank["rain_or_snow_reported_when"]
    M["RainWhenBlankAfter"] = pct(rs["after_switch"]["precip_blank"])
    M["RainAnyAfter"] = pct(rs["after_switch"]["any_report"])
    # inbound check
    M["UnmatchedTwentyFour"] = pct(1 - load("compare_points.json")["matched_inbound"]["share_rows"])
    M["UnmatchedDelay"] = pct(load("compare_points.json")["matched_inbound"]["delay_rate_unmatched"])
    M["MatchedDelay"] = pct(load("compare_points.json")["matched_inbound"]["delay_rate_matched"])
    # tuning
    for m in ("rf", "hgb"):
        for p in MAIN_POINTS:
            t = load(f"trees_{m}_{p}_cv.json")
            M[f"CV{MT[m]}{PT[p]}"] = f3(t["chosen"]["cv_mean_auc"]) if t else DASH
            M[f"TuneMin{MT[m]}{PT[p]}"] = f"{t['wall_seconds'] / 60:.0f}" if t else DASH
    for p in MAIN_POINTS:
        c = load(f"baseline_{p}_cv.json")
        M[f"CVLog{PT[p]}"] = f3(c["chosen"]["cv_mean_auc"])
        M[f"NSetLog{PT[p]}"] = str(c["grid"]["n_settings"])
    if tp:
        M["NTest"] = n(tp["n_rows"])
        M["NTestDays"] = str(tp["n_days"])
        M["NTestWeeks"] = str(tp["n_weeks"])
        M["MatchedShareTest"] = pct(tp["matched_inbound_share"])
        M["TestCommit"] = tp["commit"][:7]
    else:
        M.update({"NTest": DASH, "NTestDays": DASH, "NTestWeeks": DASH, "MatchedShareTest": DASH, "TestCommit": DASH})
    M["NBoot"] = n(N_BOOT)
    M["NCVDays"] = str(cv["runs"]["day"]["n_blocks"]) if cv else DASH
    M["NCVWeeks"] = str(cv["runs"]["week"]["n_blocks"]) if cv else DASH
    macros_for(M, run(test, "day"), "Test")
    macros_for(M, run(test, "week"), "TestWk")
    macros_for(M, run(test, "day_matched_inbound"), "TestMatched")
    macros_for(M, run(cv, "day"), "CV")
    macros_for(M, run(cv, "week"), "CVWk")
    macros_for(M, run(cv, "day_matched_inbound"), "CVMatched")
    with open(GEN / "draft_numbers.tex", "w") as f:
        f.write("% generated by src/make_draft.py from results/*.json -- do not edit\n")
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    results_table(run(test, "day"), GEN / "table_results.tex", "2025 test, day-level bootstrap")
    gaps_table(test, cv, GEN / "table_gaps.tex")
    cv_table(cv, GEN / "table_cv.tex")
    figure(run(test, "day"), "key_figure", "2025 test ROC AUC", 2025)
    figure(run(cv, "day"), "key_figure_cv", "2024 out-of-fold ROC AUC", 2024)
    print(f"wrote {len(M)} macros, 3 tables, 2 figures")


if __name__ == "__main__":
    main()
