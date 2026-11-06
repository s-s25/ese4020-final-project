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
    lg, rh, ot = db["logistic_week_out"], db["floor_route_hour"], db["floor_always_on_time"]
    gap = bw["paired_gaps"]["logistic_minus_route_hour_floor_auc"]
    naive = bw["naive_flight_bootstrap_for_comparison"]["logistic_week_out_auc"]
    ratio = bw["naive_flight_bootstrap_for_comparison"]["width_ratio_day_over_flight"]
    pen_name = {"l2": "ridge (l2)", "l1": "lasso (l1)"}[ch["penalty"]]
    repo = REPO_URL_FILE.read_text().strip() if REPO_URL_FILE.exists() else "[FILL IN: repo link]"
    grid_c = cv["grid"]["C"]
    top = cv["top3_settings"]
    tests = subprocess.run([".venv/bin/python", "-m", "pytest", "-q", "tests"], capture_output=True, text=True, cwd=ROOT).stdout
    m = re.search(r"(\d+) passed", tests)
    n_tests = m.group(1) if m else "?"

    txt = f"""# How much do later information and boosting improve flight-delay prediction?

## Group
Group [FILL IN], Stephen and Danny

## Changes since the proposal
Following the feedback: one cutoff function (scheduled departure converted to UTC, events strictly before the cutoff) now serves both the two-hours-out inbound features and the morning-of weather; morning-of weather will come from the latest report before the cutoff at both origin and destination; we checked the clock of each source (BTS: local clock time with daylight saving; LCDv2: local standard time, verified against the fixed-UTC synoptic reports); the error bar is a day-level bootstrap on out-of-fold 2024 predictions. Deviation: the proposal's "route-and-hour 2024 delay rate" floor is now fit inside each training fold, as the feedback asked.

## Data
BTS 2024 file: {y24['n_full_file']:,} flights, {y24['raw_columns_per_csv'][0]} columns, {len(ds['core30_airports'])} Core 30 airports. Core 30 to Core 30: {y24['n_core30_all']:,}; dropped {y24['cancelled']:,} cancelled ({y24['cancelled_pct']}%) and {y24['diverted']:,} diverted ({y24['diverted_pct']}%), leaving N = {y24['n_after_drop']:,} (feature table {y24['feature_table_shape_week_out'][0]:,} x {y24['feature_table_shape_week_out'][1]}); output ArrDel15, rate {y24['delay_rate_pct']}%; tail number never missing. 2025 built the same way: N = {y25['n_after_drop']:,} ({y25['feature_table_shape_week_out'][0]:,} x {y25['feature_table_shape_week_out'][1]}) after {y25['cancelled_pct']}% cancelled and {y25['diverted_pct']}% diverted; these match the proposal exactly. {len(ds['week_out_features'])} week-out inputs: carrier, origin, destination, scheduled departure hour, weekday, month, distance. LCDv2 weather for all 30 stations and both years is downloaded ({lcd['n_files']} files) but not joined yet.

## Split
2025 is the test set and stays untouched until the end: no outcome rate, fit or plot on it after the proposal's counts. Tuning uses a fixed random subsample of {cv['n_subsample']:,} 2024 flights (seed {cv['seed']}) with 5-fold GroupKFold grouped by ISO calendar week ({ds['years']['2024']['n_weeks']} weeks, deterministic assignment), so no week is split across folds. One-hot vocabularies, distance scaling and the floor's route-hour rates are fit inside each training fold. Validation data are the out-of-fold predictions. Seeds: {cv['seed']} for the subsample, the saga solver and the bootstrap.

## Baseline
Logistic regression (saga, max_iter {cv['max_iter']}, {cv['total_convergence_warnings']} convergence warnings) on the 7 inputs, one-hot plus standardized distance. Grid: penalty in {{ridge l2, lasso l1}} x C in {{{', '.join(f'{c:g}' for c in grid_c)}}} ({cv['grid']['n_settings']} settings, results/cv_grid.csv). CV chose {pen_name}, C = {ch['C']:g}: mean CV AUC {ch['cv_mean_auc']:.4f}, fold SD {ch['cv_sd_auc']:.4f}, SE {ch['cv_se_auc']:.4f}; the grid took {cv['grid_wall_seconds']/60:.0f} min on {cv['n_jobs']} cores.

## Result
Out-of-fold ROC AUC {fmt_ci(lg['auc'])}, average precision {fmt_ci(lg['ap'])}, Brier {fmt_ci(lg['brier'])}. Floors on the same rows: route-and-hour rate AUC {fmt_ci(rh['auc'])}, AP {fmt_ci(rh['ap'])}; always on time AUC {fmt_ci(ot['auc'])}, AP {fmt_ci(ot['ap'])}. Paired gap, logistic minus route-hour floor: AUC {gap['diff_estimate']:+.3f} [{gap['diff_ci_low']:+.3f}, {gap['diff_ci_high']:+.3f}]. Intervals are 95% percentile intervals from {bw['n_boot']:,} resamples of whole days ({bw['n_days']} days, seed {bw['seed']}). A naive per-flight bootstrap gives [{naive['ci_low']:.3f}, {naive['ci_high']:.3f}], {ratio:.1f} times narrower.

## Issues found
(1) Picking the best of {cv['grid']['n_settings']} settings on the same folds makes the CV AUC slightly optimistic; the top three settings are within {top[0]['mean_auc'] - top[2]['mean_auc']:.4f} AUC of each other and {cv['n_settings_within_one_se_of_best']} settings lie within one SE of the best, so the choice barely matters. (2) LCDv2 files skip one hourly row on the spring-forward day and repeat one on the fall-back day at {lcd['n_files_with_clock_time_signature']} of {lcd['n_files']} station-years, including Phoenix and Honolulu which never change clocks: an artifact, not clock time; the synoptic rows prove the DATE column is local standard time. (3) Every 2025 station file has a 91-hour gap ending 2 September 2025 (the v1 to v2 switch); FLL 2024 is missing 29 days from April and LAS and TPA have many gaps. (4) The v2 download is in metric units with some out-of-range values. (5) BTS actual times equal schedule plus delay on the local clock for {tz['dep_clock_matches_sched_plus_delay_pct']}% of departures ({tz['dep_clock_matches_on_dst_days_pct']}% on changeover days), so delays are the safe way to place actual events in UTC. (6) Week-out AUC is low, as expected for schedule-only inputs.

## Next steps
Danny: two-hours-out inbound-aircraft features from the full BTS file through the cutoff function, then the logistic pipeline and bootstrap at that point. Stephen: weather join at both airports through the same function (parse sky conditions and present weather, clip bad values, fill the gaps), the morning-of logistic run, then random forest and boosting with 20 random-search trials per model on the same folds, and the three-point figure. Both: refit on all of 2024 and draft the paper by 16 November.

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
