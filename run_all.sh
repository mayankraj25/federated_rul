#!/bin/bash
# Rebuild every result from the raw files: data, training, ranges, final scores.
# Seeds run one after another: they share one GPU, so running side by side is no faster.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

if [ ! -x "$PY" ]; then
    python3 -m venv .venv
    "$PY" -m pip install -q -r requirements.txt
fi
mkdir -p results/logs

echo "1/5 data";       $PY 01_prepare_data.py
echo "2/5 baselines";  $PY 02_baselines.py | tee results/logs/02.txt
echo "3/5 federated";  $PY 03_federated.py | tee results/logs/03.txt
echo "4/5 ranges";     $PY 04_ranges.py
echo "5/5 evaluate";   $PY 05_evaluate.py "${1:-test}"
echo "Done. Start the demo with: .venv/bin/streamlit run app.py"
