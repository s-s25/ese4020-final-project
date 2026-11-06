# AI use log

One line per major step done with Claude Code (model: Claude Fable 5.1). Dates are 2026.

- 11-06: Claude Code read docs/proposal.md and the instructor/TA feedback, set up .venv (requirements.txt pinned), .gitignore, Makefile skeleton.
- 11-06: Claude Code wrote src/config.py (constants, Core 30, WBANs, seed 4020) and src/download.py; ran the BTS 2024-2025 and LCDv2 downloads in the background (logs/download.log).
- 11-06: Claude Code wrote src/clean_bts.py (BTS zips -> Parquet, Core 30 filter, week-out features, data_summary.json) and checked it on January 2024 (110 raw columns).
- 11-06: Claude Code wrote src/cutoff.py (one cutoff rule, BTS local-time and LCD standard-time to UTC, cutoffs) and tests/test_cutoff.py (hand-checked flights); all tests pass.
- 11-06: Claude Code wrote src/bootstrap.py (weighted-metric day-level bootstrap) and tests/test_bootstrap.py (matches sklearn metrics).
- 11-06: Claude Code wrote src/check_lcd.py and found the DST-day artifact in LCDv2 (missing/duplicated hour at every station incl. PHX/HNL); verified with synoptic FM-12 hours that DATE is local standard time as documented.
- 11-06: Claude Code wrote src/baseline_week_out.py, src/run_bootstrap.py, src/check_bts_times.py and the Makefile.
