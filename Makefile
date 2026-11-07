# ESE 4020 final project: baseline checkpoint pipeline. Every target is rerunnable from scratch.
PY := .venv/bin/python
SHELL := /bin/bash

.PHONY: all venv download verify_data clean_data test baseline bootstrap figure txt

all: download clean_data test baseline bootstrap figure txt

venv:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

download:            ## BTS 2024-2025 zips + LCDv2 station-years into data/raw/ (cached)
	mkdir -p logs && $(PY) -m src.download 2>&1 | tee logs/download.log

verify_data:         ## check data/raw against the 2026-11-06 snapshot (docs/data_raw.sha256)
	shasum -a 256 -c --quiet docs/data_raw.sha256 && echo "data/raw matches the snapshot"

clean_data:          ## raw zips -> data/processed/*.parquet + results/data_summary.json
	$(PY) -m src.clean_bts 2>&1 | tee logs/clean_bts.log

test:                ## cutoff-rule and bootstrap unit tests
	$(PY) -m pytest -q tests

baseline:            ## week-out logistic baseline: CV grid, OOF predictions, floors
	$(PY) -m src.baseline_week_out 2>&1 | tee logs/baseline_week_out.log

bootstrap:           ## day-level bootstrap intervals -> results/baseline_week_out.json
	$(PY) -m src.run_bootstrap 2>&1 | tee logs/bootstrap.log

two_hours_out:       ## stretch: inbound-aircraft features, logistic grid and bootstrap at T-2h
	$(PY) -m src.features_two_hours_out 2>&1 | tee logs/features_two_hours_out.log
	$(PY) -m src.baseline_week_out --point two_hours_out --n-jobs 10 2>&1 | tee logs/baseline_two_hours_out.log
	$(PY) -m src.run_bootstrap --point two_hours_out 2>&1 | tee logs/bootstrap_two_hours_out.log

figure:              ## baseline.png
	$(PY) -m src.make_figure

txt:                 ## baseline.txt from results/*.json, with word count
	$(PY) -m src.make_baseline_txt
