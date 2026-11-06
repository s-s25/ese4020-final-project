# ese4020-final-project
@s-s25 @Danny | Repository for ESE 4020 final project.

Question: how much do later information (week out -> morning of -> two hours out) and model
flexibility improve prediction of 15+ minute arrival delays on 2025 Core 30 routes? See docs/proposal.md.

## Reproduce the baseline checkpoint

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make download      # BTS 2024-2025 monthly zips (~700 MB) + NOAA LCDv2 station-years into data/raw/
make clean_data    # -> data/processed/*.parquet, results/data_summary.json
make test          # cutoff rule, bootstrap, inbound-feature tests
make baseline      # week-out logistic grid (5-fold week-grouped CV on a 1M 2024 subsample, seed 4020)
make bootstrap     # day-level bootstrap intervals -> results/baseline_week_out.json
make figure txt    # baseline.png, baseline.txt (every number comes from results/*.json)
make two_hours_out # stretch: inbound-aircraft features and the same pipeline at T-2h
```
Long steps are best run under `nohup ... > logs/x.log &`. Random seed 4020 everywhere.
`results/timezones.md` records what we found about each source's clock. `AI_LOG.md` logs AI use.
Layout: `src/` scripts, `tests/` pytest, `data/` (ignored), `results/` machine-written outputs.
