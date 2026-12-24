#!/bin/bash
# Rebuild every result from the raw files: data, training, ranges, final scores.
# Training for the five seeds runs in parallel, JOBS seeds at a time.
set -euo pipefail
cd "$(dirname "$0")"
JOBS=3
PY=.venv/bin/python

if [ ! -x "$PY" ]; then
    python3 -m venv .venv
    "$PY" -m pip install -q -r requirements.txt
fi
mkdir -p results/logs

echo "1/5 data";       $PY 01_prepare_data.py
echo "2/5 baselines";  for s in 0 1 2 3 4; do echo $s; done |
    xargs -P $JOBS -I{} sh -c "$PY 02_baselines.py {} > results/logs/02_seed{}.txt 2>&1"
echo "3/5 federated";  for s in 0 1 2 3 4; do echo $s; done |
    xargs -P $JOBS -I{} sh -c "$PY 03_federated.py {} > results/logs/03_seed{}.txt 2>&1"
echo "4/5 ranges";     $PY 04_ranges.py
echo "5/5 evaluate";   $PY 05_evaluate.py "${1:-test}"
echo "Done. Start the demo with: .venv/bin/streamlit run app.py"
