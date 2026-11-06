"""baseline.txt from results/*.json only. Prints the word count (headings excluded)."""
import json
import re
import subprocess

from src.config import RESULTS, ROOT

REPO_URL_FILE = RESULTS / "repo_url.txt"


def fmt_ci(r, nd=3):
    return f"{r['estimate']:.{nd}f} [{r['ci_low']:.{nd}f}, {r['ci_high']:.{nd}f}]"


def main() -> None:
    ds = json.load(open(RESULTS / "data_summary.json"))
    bw = json.load(open(RESULTS / "baseline_week_out.json"))
    cv = bw["cv"]
    lcd = json.load(open(RESULTS / "lcd_check.json"))["summary"]
    tz = json.load(open(RESULTS / "bts_time_check.json"))
    y24, y25 = ds["years"]["2024"], ds["years"]["2025"]
    ch = cv["chosen"]
    db = bw["day_bootstrap"]
    lg, rh, ot = db["logistic"], db["floor_route_hour"], db["floor_always_on_time"]
    gap = bw["paired_gaps"]["logistic_minus_route_hour_floor_auc"]
    naive = bw["naive_flight_bootstrap_for_comparison"]["logistic_auc"]
    ratio = bw["naive_flight_bootstrap_for_comparison"]["width_ratio_day_over_flight"]
    pen_name = {"l2": "ridge (l2)", "l1": "lasso (l1)"}[ch["penalty"]]
    repo = REPO_URL_FILE.read_text().strip() if REPO_URL_FILE.exists() else "[FILL IN: repo link]"
    grid_c = cv["grid"]["C"]
    top = cv["top3_settings"]
    tests = subprocess.run([".venv/bin/python", "-m", "pytest", "-q", "tests"], capture_output=True, text=True, cwd=ROOT).stdout
    m = re.search(r"(\d+) passed", tests)
    n_tests = m.group(1) if m else "?"

    two = RESULTS / "baseline_two_hours_out.json"
    if two.exists():
        t2 = json.load(open(two))
        l2 = t2["day_bootstrap"]["logistic"]["auc"]
        g2 = t2["paired_gaps"]["logistic_minus_route_hour_floor_auc"]
        c2 = t2["cv"]["chosen"]
        f2 = json.load(open(RESULTS / "features_two_hours_out.json"))["2024"]["inbound_status_share"]
        two_txt = (f" Stretch, BTS only: adding scheduled turn time and the inbound plane's status and delay at T-2h via the cutoff function "
                   f"({t2['cv']['n_inputs']} inputs; {100*f2['airborne']:.0f}% still airborne) gives AUC {fmt_ci(l2)}, "
                   f"gap over the floor {g2['diff_estimate']:+.3f} [{g2['diff_ci_low']:+.3f}, {g2['diff_ci_high']:+.3f}].")
        next_danny = "Danny: check the inbound-leg matching (6% of flights have no prior leg), then rerun two hours out on all of 2024."
    else:
        two_txt = ""
        next_danny = "Danny: two-hours-out inbound-aircraft features from the full BTS file through the cutoff function, then the same pipeline at that point."

    txt = f"""# How much do later information and boosting improve flight-delay prediction?

## Group
Group [FILL IN], Stephen and Danny

## Changes since the proposal
Per the feedback: one cutoff function (scheduled departure in UTC; an event counts only if stamped strictly before the cutoff) serves both the inbound features and the morning-of weather at both airports. We verified each source's clock (BTS local clock time, LCDv2 local standard time). The error bar is a day-level bootstrap on out-of-fold 2024 predictions; the route-and-hour floor is fit inside each training fold.

## Data
BTS 2024: {y24['n_full_file']:,} flights, {y24['raw_columns_per_csv'][0]} columns; Core 30 to Core 30 {y24['n_core30_all']:,}; dropped {y24['cancelled']:,} cancelled ({y24['cancelled_pct']}%) and {y24['diverted']:,} diverted ({y24['diverted_pct']}%); feature table {y24['feature_table_shape_week_out'][0]:,} x {y24['feature_table_shape_week_out'][1]}; output ArrDel15, rate {y24['delay_rate_pct']}%; no missing tail numbers. 2025: {y25['feature_table_shape_week_out'][0]:,} x {y25['feature_table_shape_week_out'][1]}. All counts match the proposal. Inputs: carrier, origin, destination, departure hour, weekday, month, distance. LCDv2 ({lcd['n_files']} station-years) is downloaded, not joined.

## Split
2025 is the test set, untouched until the end. Tuning uses a fixed random subsample of {cv['n_subsample']:,} 2024 flights (seed {cv['seed']}) with 5-fold GroupKFold by ISO calendar week ({y24['n_weeks']} weeks), so no week is split across folds. One-hot vocabularies, scaling and the floor's route-hour rates are fit inside each training fold; validation = the out-of-fold predictions. Seed {cv['seed']} everywhere.

## Baseline
Logistic regression (saga, max_iter {cv['max_iter']}; {cv['total_convergence_warnings']} convergence warnings, all lasso C <= 0.01). Grid: ridge (l2), lasso (l1) x C in {{{', '.join(f'{c:g}' for c in grid_c)}}}, {cv['grid']['n_settings']} settings (results/cv_grid.csv). CV chose {pen_name}, C = {ch['C']:g}: mean CV AUC {ch['cv_mean_auc']:.4f}, fold SD {ch['cv_sd_auc']:.4f}, SE {ch['cv_se_auc']:.4f}.

## Result
Week out, out-of-fold: ROC AUC {fmt_ci(lg['auc'])}, average precision {fmt_ci(lg['ap'])}, Brier {fmt_ci(lg['brier'])}. Floors on the same rows: route-and-hour rate AUC {fmt_ci(rh['auc'])}, AP {fmt_ci(rh['ap'])}; always on time AUC {ot['auc']['estimate']:.1f}, AP {ot['ap']['estimate']:.3f}. Paired gap, logistic minus route-hour floor: AUC {gap['diff_estimate']:+.3f} [{gap['diff_ci_low']:+.3f}, {gap['diff_ci_high']:+.3f}]. Intervals: 95% percentile, {bw['n_boot']:,} resamples of whole days ({bw['n_days']} days); a per-flight bootstrap is {ratio:.1f} times too narrow.{two_txt}

## Issues found
(1) Picking the best of {cv['grid']['n_settings']} settings on the same folds makes the CV AUC slightly optimistic, but the top three differ by under 0.00001 and {cv['n_settings_within_one_se_of_best']} settings lie within one SE of the best. (2) LCDv2 skips one hourly row on the spring-forward day and repeats one on the fall-back day in {lcd['n_files_with_clock_time_signature']} of {lcd['n_files']} station-years, even at Phoenix and Honolulu, which never change clocks: an artifact, and the synoptic rows prove the column is standard time. (3) Every 2025 weather file has a 91-hour gap ending 2 September 2025 (v1 to v2 switch); FLL 2024 lacks 29 days; LAS and TPA have many gaps; values are metric, some out of range.

## Next steps
{next_danny} Stephen: weather join at both airports through the cutoff function, the morning-of run, then random forest and boosting (20 random-search trials each, same folds) and the three-point figure. Both: refit on all of 2024, draft the paper by 16 November.

## Code
{repo}
"""
    (ROOT / "baseline.txt").write_text(txt)
    body = "\n".join(l for l in txt.splitlines() if not l.startswith("#"))
    n_words = len(body.split())
    print(txt)
    print(f"WORD COUNT (headings excluded): {n_words}; tests passed: {n_tests}")
    assert n_words < 500, "over 500 words"


if __name__ == "__main__":
    main()
