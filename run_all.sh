#!/usr/bin/env bash
# Rebuild every development result (Q1-Q5 a-d) from the raw data. The TEST evaluation is deliberately not part
# of this script: run src/final_test.py once, after the selection is frozen.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p results/logs
$PY src/get_data.py
$PY src/environment.py
for step in q1_data_prep q2_classification q3_regression q4_trees_ensembles q5_model_selection; do
  echo "== $step $(date '+%H:%M:%S')"
  $PY "src/$step.py" > "results/logs/${step%%_*}.log" 2>&1
done
echo "== done $(date '+%H:%M:%S')"
