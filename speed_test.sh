#!/usr/bin/env bash
# Speed test: the same job (training week + 1 month of history, 10 trees, no predictions) on 1-18 cores.
# Fit times go to results/speed.csv.
set -euo pipefail
cd "$(dirname "$0")"
echo 'name,history_days,train_rows,trees,fit_seconds,cores' > results/speed.csv
for c in 1 2 4 8 18; do
  CORES=$c HISTORY_DAYS=30 TREES=10 CLIP=600 PREDICT=0 NAME=speed_${c}cores ./run.sh | sed 's/\[Stage[^]]*\]//g; s/^ *//' | grep -E 'fitted|rror|xception'
done
cat results/speed.csv
