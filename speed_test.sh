#!/usr/bin/env bash
# Speed test: the same job (training week + 1 month of history, 10 trees, no predictions) on 1-18 cores.
# Fit times go to results/speed.csv (or $RESULTS/speed.csv).
set -euo pipefail
cd "$(dirname "$0")"
RESULTS=${RESULTS:-results}; mkdir -p "$RESULTS"
echo 'name,history_days,train_rows,trees,fit_seconds,cores' > "$RESULTS/speed.csv"
for c in 1 2 4 8 18; do
  CORES=$c HISTORY_DAYS=30 TREES=10 CLIP=600 PREDICT=0 NAME=speed_${c}cores ./run.sh | sed 's/\[Stage[^]]*\]//g; s/^ *//' | grep -E 'fitted|rror|xception'
done
cat "$RESULTS/speed.csv"
