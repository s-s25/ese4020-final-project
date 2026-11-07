# AI use log

One line per major step done with Claude Code (model: Claude Fable 5.1). Dates are 2026.

- 11-06: Claude Code read docs/proposal.md and the instructor/TA feedback, set up .venv (requirements.txt pinned), .gitignore, Makefile skeleton.
- 11-06: Claude Code wrote src/config.py (constants, Core 30, WBANs, seed 4020) and src/download.py; ran the BTS 2024-2025 and LCDv2 downloads in the background (logs/download.log).
- 11-06: Claude Code wrote src/clean_bts.py (BTS zips -> Parquet, Core 30 filter, week-out features, data_summary.json) and checked it on January 2024 (110 raw columns).
- 11-06: Claude Code wrote src/cutoff.py (one cutoff rule, BTS local-time and LCD standard-time to UTC, cutoffs) and tests/test_cutoff.py (hand-checked flights); all tests pass.
- 11-06: Claude Code wrote src/bootstrap.py (weighted-metric day-level bootstrap) and tests/test_bootstrap.py (matches sklearn metrics).
- 11-06: Claude Code wrote src/check_lcd.py and found the DST-day artifact in LCDv2 (missing/duplicated hour at every station incl. PHX/HNL); verified with synoptic FM-12 hours that DATE is local standard time as documented.
- 11-06: Claude Code wrote src/baseline_week_out.py, src/run_bootstrap.py, src/check_bts_times.py and the Makefile.
- 11-06: Claude Code ran src.clean_bts (all proposal counts reproduced exactly), src.check_bts_times and src.write_timezones_md; timed single saga fits on fold 0 (ridge C=1: 539 s, lasso C=1: 159 s) and launched the 14-setting x 5-fold grid on the 1M subsample with 10 workers.
- 11-06: Claude Code ran the week-out grid (42 min), fixed a 0/0 bug in the weighted average precision found by the bootstrap, ran src.run_bootstrap, src.make_figure and src.make_baseline_txt; launched the two-hours-out features (src.features_two_hours_out) and grid.
- 11-06: Claude Code ran the two-hours-out grid and bootstrap, regenerated baseline.png and baseline.txt (word count printed by src.make_baseline_txt), committed and pushed to the private GitHub repo.
- 11-07: Claude Code (model: Claude Opus 5.5) backed up data/raw and logs/ to Stephen's personal Google Drive with rclone, wrote docs/data_raw.sha256 (84 raw files), a `make verify_data` target and the README "Getting the data" section so teammates can use the same snapshot.
