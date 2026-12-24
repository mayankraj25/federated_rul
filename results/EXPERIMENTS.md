# Experiment log

**Rules.** One change at a time. Every choice uses validation engines only; `tune.py`
cannot load test or demo engines. Numbers are RMSE in flights (life capped at 125) over
every flight of the validation engines, as the mean of seeds 0, 1 and 2.

**Reading the numbers.** The same validation engines pick the best round and the settings,
so these scores are a little optimistic. With 10 validation engines in FD001 and FD003,
differences below about 0.3 are within seed-to-seed noise.

## Part A: the prediction model (FedAvg unless stated)

| # | Change | Why | FD001 | FD002 | FD003 | FD004 | Mean | Decision |
|---|---|---|---|---|---|---|---|---|
| 0 | Start: window 50, 25 rounds, weights by size | first working version | 14.89 | 15.63 | 12.19 | 14.07 | 14.19 | reference |
| 1 | 12 rounds | best round was 6-8 of 25 | 15.02 | 15.72 | 12.08 | 14.51 | 14.33 | kept: half the time, no real loss |
| 2 | sensor smoothing, span 10 | less sensor noise | 15.18 | 15.90 | 13.23 | 14.04 | 14.59 | dropped |
| 3 | window 30 | common in papers | 16.20 | 17.79 | 14.92 | 17.65 | 16.64 | dropped |
| 4 | equal client weights | small operators had little say | 13.93 | 15.36 | 12.60 | 14.21 | 14.03 | kept (small gain) |
| 5 | learning rate 0.0005 (vs 1) | steadier rounds | 14.14 | 15.44 | 12.41 | 15.25 | 14.31 | dropped |
| 6 | 3 local epochs (vs 1) | fewer rounds needed | 15.65 | 16.61 | 13.47 | 14.57 | 15.07 | dropped: clients drift apart |
| 7 | window 80 | #3 showed longer is better | 13.25 | 13.66 | 11.91 | 13.04 | 12.96 | **kept** |
| 8 | window 120 (vs 4) | even longer | 13.77 | 13.33 | 12.30 | 13.13 | 13.13 | dropped: slower, no gain over 80 |
| 9 | flight number as input (vs 4) | airlines know engine age | 12.85 | 14.85 | 12.03 | 14.66 | 13.60 | retest on 7 |
| 10 | dropout 0.4 (vs 4) | less overfitting | 13.92 | 15.73 | 13.49 | 14.61 | 14.44 | dropped |
| 11 | LSTM size 128 (vs 4) | more capacity | 13.18 | 15.37 | 11.21 | 13.55 | 13.33 | retest on 7 |
| 12 | FedProx, mu 0.01 (vs 4) | limits client drift | 13.71 | 15.12 | 12.55 | 14.24 | 13.90 | no real difference |
| 13 | LSTM size 128 (vs 7) | from #11 | 13.07 | 12.90 | 11.42 | 13.52 | 12.73 | dropped for #14 |
| 14 | flight number as input (vs 7) | from #9 | 11.96 | 13.14 | 10.88 | 13.22 | 12.30 | **kept** |
| 15 | 20 rounds (vs 7) | best round was often the last | 13.44 | 13.99 | 11.80 | 13.47 | 13.18 | dropped |
| 16 | pooled, learning rate 0.0003 (vs pooled 11.17) | pooled peaked by round 3-7 | 11.95 | 13.04 | 10.17 | 12.79 | 11.99 | dropped |
| 17 | local, learning rate 0.0003 (vs local 11.87) | give local-only a fair chance | 13.77 | 13.49 | 12.38 | 13.71 | 13.34 | dropped |
| 18 | LSTM size 128 (vs 14) | retest with age | 11.49 | 13.06 | 9.92 | 12.00 | 11.62 | **kept** |
| 19 | learning rate 0.0005 (vs 14) | steadier rounds | 12.36 | 13.72 | 11.47 | 13.77 | 12.83 | dropped |
| 20 | FedProx, mu 0.1 (vs 14) | stronger pull | 11.90 | 14.42 | 11.34 | 13.79 | 12.86 | dropped, mu stays 0.01 |
| 21 | 20 rounds (vs 18) | best round was the last in every seed | 11.92 | 13.04 | 10.65 | 11.21 | 11.71 | dropped, no gain |
| 22 | learning rate 0.002 (vs 18) | #19 showed lower is worse | 11.76 | 13.37 | 10.10 | 12.02 | 11.81 | dropped |

**Locked for the final run: setting 18.** Runs 2-6 are compared with run 1. References at window 80 without age: local-only 13.01, pooled 12.47.
References at window 80 with age (setting 14): local-only 11.87, pooled 11.17. Both baselines
gained from age as well, so at size 64 local-only was ahead of FedAvg (12.30).
References at the kept setting 18: **local-only 11.05, pooled 11.09, FedAvg 11.62**. On validation,
federated training does NOT beat local-only. Local-only picks its best epoch separately for each
operator, on as few as 10 engines, which flatters it somewhat; the test set decides.

A slip worth recording: the first try at run 1 passed its arguments wrongly, so "local",
"pooled" and "fedavg" all silently ran the default FedAvg and printed identical numbers.
`tune.py` now stops on an unknown method.

## Part B: the ranges

Base model: the locked FedAvg model. Validation engines, all flights, engines counted equally,
mean of seeds 0-4. Goal: 90% for each operator, then as narrow as possible. "Near failure" means
30 or fewer true flights left.

| # | Change | Why | FD001 | FD002 | FD003 | FD004 | Mean width | Near-failure coverage / width | Decision |
|---|---|---|---|---|---|---|---|---|---|
| - | plain conformal | the method to beat | 0.890 | 0.840 | 0.905 | 0.880 | 30.7 | 0.995 / 33.3 | baseline |
| - | ours, first version: absolute error, bands 0-30/31-60/61+ | | 0.936 | 0.885 | 0.950 | 0.911 | 34.3 | 0.938 / 15.2 | reference |
| 23 | split the top band at 100 | 61+ mixes wearing and healthy engines | 0.933 | 0.884 | 0.944 | 0.909 | 33.5 | 0.938 / 15.2 | **kept**: closest to 90%, narrower |
| 24 | start from the network's quantiles | width can adapt per flight | 0.938 | 0.883 | 0.949 | 0.908 | 33.2 | 0.923 / 15.5 | dropped: a tie, more complex |
| 25 | divide errors by the network's own sd | same | 0.942 | 0.884 | 0.953 | 0.909 | 33.4 | 0.936 / 16.0 | dropped: a tie, more complex |

Ablations, not candidates: without flying condition 34.3 wide with the same coverage, so the
condition adds almost nothing once sensors are scaled per condition. Without bands (operator
only) 37.9 wide and 39.5 near failure, so the RUL bands do most of the work.

Stopped here: 25 experiments reached. Settings were committed before the test set was scored.
