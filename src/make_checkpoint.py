"""Checkpoint (16 Nov) outputs from results/*.json only:
  figures/three_points.pdf/.png  out-of-fold AUC by prediction point, logistic + route-hour floor
  paper/gen/numbers.tex, paper/gen/three_points.pdf          one \\newcommand per number quoted in paper/checkpoint.tex
Usage: python -m src.make_checkpoint
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS, ROOT

GEN = ROOT / "paper" / "gen"
FIG = ROOT / "figures"
POINTS = {"WeekOut": "week_out", "MorningOf": "morning_of", "TwoHrsBts": "two_hours_out", "TwoHrs": "two_hours_out_wx"}
BLUE, GRAY, INK = "#2a78d6", "#52514e", "#0b0b0b"


def load(name):
    return json.load(open(RESULTS / name))


def f3(x):
    return f"{x:.3f}"


def signed(x):
    return f"{x:+.3f}".replace("-", "$-$")


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def n(x):
    return f"{int(x):,}".replace(",", "{,}")


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    data, wx, inb, cmp_ = (load("data_summary.json"), load("weather_summary.json"),
                           load("inbound_check.json"), load("compare_points.json"))
    res = {k: load(f"baseline_{v}.json") for k, v in POINTS.items()}
    M = {}
    for y, tag in (("2024", "TwentyFour"), ("2025", "TwentyFive")):
        d = data["years"][y]
        M[f"NFull{tag}"] = n(d["n_full_file"])
        M[f"NCore{tag}"] = n(d["n_after_drop"])
        # 2025 is the test set: its outcome rate is deliberately not computed (data_summary.json note)
        M[f"DelayRate{tag}"] = f"{d['delay_rate_pct']:.1f}\\%" if "delay_rate_pct" in d else "held out"
        M[f"CancelPct{tag}"] = f"{d['cancelled_pct']:.1f}\\%"
        M[f"DivertPct{tag}"] = f"{d['diverted_pct']:.1f}\\%"
        j = wx["join"][y]
        M[f"MorningShape{tag}"] = f"{n(j['morning_of']['table_shape'][0])} $\\times$ {j['morning_of']['table_shape'][1]}"
        M[f"TwoShape{tag}"] = f"{n(j['two_hours_out_wx']['table_shape'][0])} $\\times$ {j['two_hours_out_wx']['table_shape'][1]}"
        M[f"PrecipMissing{tag}"] = pct(j["morning_of"]["share_missing_or_stale"]["wx_o_precip"])
        M[f"TempMissing{tag}"] = pct(j["morning_of"]["share_missing_or_stale"]["wx_o_temp"])
        M[f"CeilMissing{tag}"] = pct(j["morning_of"]["share_missing_or_stale"]["wx_o_ceil"])
        r = inb[y]["reason_share"]
        M[f"Unmatched{tag}"] = pct(1 - r["matched"])
    d24 = data["years"]["2024"]
    M["NRawCols"] = str(d24["raw_columns_per_csv"][0])
    M["NCoreAllTwentyFour"] = n(d24["n_core30_all"])
    M["NWeeks"] = str(d24["n_weeks"])
    L = wx["load"]
    M["LcdRawRows"] = n(L["raw_rows_all_report_types"])
    M["LcdRawCols"] = str(L["raw_columns_per_file"][0])
    M["LcdMetarRows"] = n(L["n_metar_rows"])
    M["LcdHourlyRows"] = n(L["hourly_table_shape"][0])
    M["LcdHourlyCols"] = str(L["hourly_table_shape"][1])
    M["LcdDupDropped"] = n(L["n_duplicate_utc_dropped"])
    M["LcdAdverse"] = pct(L["adverse_share"])
    M["MaxStale"] = str(wx["max_stale_hours"])
    j24 = wx["join"]["2024"]
    M["MorningMedianAge"] = f"{j24['morning_of']['median_report_age_min']:.0f}"
    M["TwoMedianAge"] = f"{j24['two_hours_out_wx']['median_report_age_min']:.0f}"
    M["MorningIsTwoHrs"] = pct(j24["morning_of"]["share_cutoff_is_two_hours_out"])

    i24 = inb["2024"]
    for key, name in (("previous_leg_ends_elsewhere", "Elsewhere"), ("turn_over_24h", "LongTurn"),
                      ("overlaps_previous_leg", "Overlap"), ("first_flight_of_tail_in_year", "FirstOfYear")):
        M[f"Reason{name}"] = pct(i24["reason_share"][key])
    M["UnmatchedDelay"] = pct(i24["delay_rate_unmatched"])
    M["MatchedDelay"] = pct(i24["delay_rate_matched"])

    for k, r in res.items():
        cv = r["cv"]
        b = r["day_bootstrap"]["logistic"]
        M[f"AUC{k}"], M[f"AUCLo{k}"], M[f"AUCHi{k}"] = f3(b["auc"]["estimate"]), f3(b["auc"]["ci_low"]), f3(b["auc"]["ci_high"])
        M[f"AP{k}"], M[f"APLo{k}"], M[f"APHi{k}"] = f3(b["ap"]["estimate"]), f3(b["ap"]["ci_low"]), f3(b["ap"]["ci_high"])
        M[f"Brier{k}"] = f3(b["brier"]["estimate"])
        g = r["paired_gaps"]["logistic_minus_route_hour_floor_auc"]
        M[f"GapFloor{k}"], M[f"GapFloorLo{k}"], M[f"GapFloorHi{k}"] = (signed(g["diff_estimate"]),
                                                                      signed(g["diff_ci_low"]), signed(g["diff_ci_high"]))
        ch = cv["chosen"]
        M[f"Pen{k}"] = {"l2": "ridge", "l1": "lasso"}[ch["penalty"]]
        M[f"C{k}"] = f"{ch['C']:g}"
        M[f"CVAUC{k}"] = f"{ch['cv_mean_auc']:.4f}"
        M[f"CVSE{k}"] = f"{ch['cv_se_auc']:.4f}"
        M[f"NIn{k}"] = str(cv["n_inputs"])
        M[f"NSet{k}"] = str(cv["grid"]["n_settings"])
        M[f"NFeat{k}"] = str(cv["folds"][0]["n_features"])
    fl = res["WeekOut"]["day_bootstrap"]["floor_route_hour"]
    M["AUCFloor"], M["AUCLoFloor"], M["AUCHiFloor"] = f3(fl["auc"]["estimate"]), f3(fl["auc"]["ci_low"]), f3(fl["auc"]["ci_high"])
    M["APFloor"] = f3(fl["ap"]["estimate"])
    M["APOnTime"] = f3(res["WeekOut"]["day_bootstrap"]["floor_always_on_time"]["ap"]["estimate"])
    M["NSub"] = n(res["WeekOut"]["n_rows"])
    M["NDays"] = str(res["WeekOut"]["n_days"])
    M["NBoot"] = n(res["WeekOut"]["n_boot"])
    M["WidthRatio"] = f"{res['WeekOut']['naive_flight_bootstrap_for_comparison']['width_ratio_day_over_flight']:.1f}"
    lcd = load("lcd_check.json")["summary"]
    M["LcdArtifactFiles"] = f"{lcd['n_files_with_clock_time_signature']} of {lcd['n_files']}"

    pg = cmp_["paired_gaps"]
    for key, name in (("morning_of_minus_week_out_auc", "MorningWeek"), ("two_hours_out_wx_minus_morning_of_auc", "TwoMorning"),
                      ("two_hours_out_wx_minus_week_out_auc", "TwoWeek"), ("two_hours_out_wx_minus_two_hours_out_auc", "TwoWxBts")):
        g = pg[key]
        M[f"Gap{name}"], M[f"GapLo{name}"], M[f"GapHi{name}"] = signed(g["diff_estimate"]), signed(g["diff_ci_low"]), signed(g["diff_ci_high"])
    mi = cmp_["matched_inbound"]
    M["MatchedShare"] = pct(mi["share_rows"])
    M["MatchedAUCWeekOut"] = f3(mi["auc"]["week_out"]["estimate"])
    M["MatchedAUCTwoHrs"] = f3(mi["auc"]["two_hours_out_wx"]["estimate"])
    g = mi["paired_gaps"]["two_hours_out_wx_minus_week_out_auc"]
    M["MatchedGap"], M["MatchedGapLo"], M["MatchedGapHi"] = signed(g["diff_estimate"]), signed(g["diff_ci_low"]), signed(g["diff_ci_high"])

    with open(GEN / "numbers.tex", "w") as f:
        f.write("% generated by src/make_checkpoint.py from results/*.json -- do not edit\n")
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote {len(M)} macros to paper/gen/numbers.tex")

    # figure: the proposal's key figure, logistic only so far
    # drawn at print size: the paper includes it at 0.85 x 5.5 in text width, so 8 pt stays 8 pt
    fig, ax = plt.subplots(figsize=(4.7, 2.9))
    xs = [0, 1, 2]
    labels = ["Week out\n(schedule)", "Morning of\n(+ weather)", "Two hours out\n(+ inbound aircraft)"]
    ax.axhline(fl["auc"]["estimate"], ls="--", lw=1.5, color=GRAY, zorder=1, label="route-and-hour floor (95% band)")
    ax.axhspan(fl["auc"]["ci_low"], fl["auc"]["ci_high"], color=GRAY, alpha=0.12, lw=0, zorder=0)
    pts = [res[k]["day_bootstrap"]["logistic"]["auc"] for k in ("WeekOut", "MorningOf", "TwoHrs")]
    y = [p["estimate"] for p in pts]
    err = [[p["estimate"] - p["ci_low"] for p in pts], [p["ci_high"] - p["estimate"] for p in pts]]
    ax.plot(xs, y, color=BLUE, lw=2, zorder=2)
    ax.errorbar(xs, y, yerr=err, fmt="o", ms=8, lw=2, capsize=4, color=BLUE, markeredgecolor="white",
                markeredgewidth=1.5, zorder=3, label="logistic regression (ridge/lasso)")
    bts = res["TwoHrsBts"]["day_bootstrap"]["logistic"]["auc"]
    ax.errorbar([2.13], [bts["estimate"]], yerr=[[bts["estimate"] - bts["ci_low"]], [bts["ci_high"] - bts["estimate"]]],
                fmt="o", ms=7, lw=1.5, capsize=3, color=BLUE, mfc="white", zorder=3,
                label="two hours out without weather")
    for x_, y_ in zip(xs, y):
        ax.annotate(f"{y_:.3f}", (x_, y_), xytext=(-12, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=8, color=INK)
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Out-of-fold ROC AUC, 2024", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "three_points.pdf", metadata={"CreationDate": None})
    fig.savefig(GEN / "three_points.pdf", metadata={"CreationDate": None})  # copy inside paper/ so the folder compiles on its own (e.g. Overleaf)
    fig.savefig(FIG / "three_points.png", dpi=200)
    print("wrote figures/three_points.pdf/.png")


if __name__ == "__main__":
    main()
