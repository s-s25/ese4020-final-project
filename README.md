# ese4020-final-project

[Submitted final paper](paper.pdf) · [Four-minute project video](https://drive.google.com/file/d/1u7mR2jefwXossUEPkgKKUcgvYQGfBVpK/view) · [1080p MP4 and captions](video/)

The PDF is the exact Canvas submission. The repository is now public. The corrected 2025 reanalysis uses the original model settings and training-only turn-time imputation. After rebuilding the corrected two-hour features and weather tables, run `python -m src.replay_two_hour_cv` to regenerate the 2024 two-hour out-of-fold predictions using the original settings and week groups. The paired estimates are in [results/compare_test.json](results/compare_test.json).

@s-s25 @Danny | Repository for ESE 4020 final project.

Question: how much do later information (week out -> morning of -> two hours out) and model
flexibility improve prediction of 15+ minute arrival delays on 2025 Core 30 routes? See docs/proposal.md.

## Getting the data

`data/` is not in git. Two ways to fill `data/raw/` (BTS zips + NOAA LCDv2 CSVs, 1.2 GB):

- **Shared snapshot (fast, recommended):** the exact files behind the checkpoint results are in
  [this Google Drive folder](https://drive.google.com/drive/folders/1PpxI3oaogHQi5cTQZQ8HgbB15K7T6X55)
  (ask Stephen for access). Download it from the Drive web UI, unzip, and copy its `data/raw/` into
  this repo so you have `data/raw/bts/*.zip` and `data/raw/lcd/*.csv`.
- **From the sources:** `make download` (about 20 min; transtats.bts.gov is slow and sometimes times out).
  It skips files that are already present, so it also fills in anything missing from the snapshot.

Then run `make verify_data`: it checks all 84 files against `docs/data_raw.sha256` (SHA-256, taken
2026-11-06). A mismatch after `make download` means a source has revised a file since the checkpoint.

## Reproduce the baseline checkpoint

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make download      # BTS 2024-2025 monthly zips (~700 MB) + NOAA LCDv2 station-years into data/raw/ (or see above)
make verify_data   # data/raw matches the checkpoint snapshot
make clean_data    # -> data/processed/*.parquet, results/data_summary.json
make test          # cutoff rule, bootstrap, inbound-feature tests
make baseline      # week-out logistic grid (5-fold week-grouped CV on a 1M 2024 subsample, seed 4020)
make bootstrap     # day-level bootstrap intervals -> results/baseline_week_out.json
make figure txt    # baseline.png, baseline.txt (every number comes from results/*.json)
make two_hours_out # stretch: inbound-aircraft features and the same pipeline at T-2h
```

## Checkpoint 16 November (data, baseline at all three points, paper outline)

```
make weather            # LCDv2 -> data/processed/weather_hourly.parquet; weather at both cutoffs (~1 min)
make morning_of         # logistic grid + bootstrap at the morning-of point
make two_hours_out_wx   # same at two hours out, weather refreshed at T-2h
make check_inbound      # inbound-leg matching breakdown
make compare            # paired gaps between points; matched-inbound robustness subset
make pdf                # figures/three_points.pdf, paper/gen/numbers.tex, paper/checkpoint.pdf
```
The submitted file is `paper/checkpoint.pdf` (official NeurIPS 2026 style, `preprint` option).

Long steps are best run under `nohup ... > logs/x.log &`. Random seed 4020 everywhere.
`results/timezones.md` records what we found about each source's clock. `AI_LOG.md` logs AI use.
Layout: `src/` scripts, `tests/` pytest, `data/` (ignored), `results/` machine-written outputs.

## Analysis Complete, 30 November (trees, the 2025 test pass, draft paper)

```
make check_lcd_blanks   # evidence for the blank-field rule now in src/weather.py (blank = none, both years)
make weather            # rebuild weather tables with that rule (2024 model inputs unchanged after imputation)
make tune_trees         # random forest + boosting, 20 random-search trials each, same subsample and folds
make refit              # every chosen setting refit on all of 2024 -> models/
make compare_cv         # paired gaps on 2024 out-of-fold predictions
make test_pass          # the single 2025 pass, only from a clean, committed tree (tag frozen-before-2025)
make compare_test       # paired 2025 gaps: day and week blocks, matched-inbound subset, difference of gaps
make draft_pdf          # paper/draft.pdf; every number from results/*.json via src/make_draft.py
```
