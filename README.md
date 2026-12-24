# Trustworthy Federated Remaining Useful Life Prediction Across Different Operators

Final year B.Tech major project. Mayank Raj (RA2311026010315), Himesh Sahoo (RA2311026010262).
Guide: Dr. S. Sakthitharan.

Four operators (NASA C-MAPSS FD001-FD004) train one model that predicts how many flights a jet
engine has left. No operator shares its rows. Every prediction comes with a range meant to be
right 90% of the time for every operator, including close to failure.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_all.sh                              # everything from raw data, about 35 min on an M3
.venv/bin/streamlit run app.py            # the demo, from saved results
```

## Files

| Script | Does | Main output |
|---|---|---|
| `01_prepare_data.py` | splits by engine, scales per flying condition, leakage checks | `data/processed/` |
| `02_baselines.py` | each operator alone; all data pooled | `models/`, `data/predictions/` |
| `03_federated.py` | FedAvg, FedProx, extra ensemble members | same, plus `results/curves/` |
| `04_ranges.py` | ensemble, quantile, plain conformal, ours | `results/ranges/`, `results/demo_flights.csv` |
| `05_evaluate.py` | all scores and figures; the only script that scores test engines | `results/final/` |
| `app.py` | the demo "Will it make it?" | |
| `common.py` | settings, windows, network and training loops shared by the above | |
| `tune.py`, `tune_ranges.py` | validation-only experiments | logged in `results/EXPERIMENTS.md` |

Every script runs on its own from the previous stage's files. `python 02_baselines.py 0 1` runs
only seeds 0 and 1. `results/RESULTS.md` has the findings, limits and panel questions.

## Data

`data/raw/` holds NASA's 12 files unchanged (`SHA256SUMS` lists their checksums). FD001 came from
<https://data.nasa.gov/docs/legacy/CMAPSSData.zip>; the other nine files in that zip are byte for
byte the same as the local copies.

## Rules the code follows

- Engines are split 60/10/20/10 into train, validation, calibration and demo. No engine is in two
  splits. Demo engines are the same for all seeds; the rest are reshuffled per seed.
- Settings were chosen on validation engines, then committed, then the test engines were scored.
- Clients send weights, window counts, validation RMSE and (for plain conformal) error histograms.
- Life is capped at 125 flights. An upper limit of 125 reads "125 or more".
