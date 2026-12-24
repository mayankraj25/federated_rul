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

Runs 2-6 are compared with run 1. References at window 80 without age: local-only 13.01, pooled 12.47.

A slip worth recording: the first try at run 1 passed its arguments wrongly, so "local",
"pooled" and "fedavg" all silently ran the default FedAvg and printed identical numbers.
`tune.py` now stops on an unknown method.
