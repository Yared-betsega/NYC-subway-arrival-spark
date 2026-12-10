#!/usr/bin/env bash
# The final models: label cap +-600 s (chosen on the validation week), 300 trees, best number kept.
# Training week only, then + 1, 3 and 6 months of history (all ending Oct 30).
# Usage:  ./run_all.sh               all four
#         ./run_all.sh 30 91         only these history sizes (days)
set -euo pipefail
cd "$(dirname "$0")"
name() { case $1 in 0) echo Spark_week;; 30) echo Spark_1mo;; 91) echo Spark_3mo;; 183) echo Spark_6mo;; *) echo Spark_${1}d;; esac; }
for days in "${@:-0 30 91 183}"; do
  for d in $days; do
    HISTORY_DAYS=$d NAME=$(name $d) TREES=300 CLIP=600 ./run.sh | sed 's/\[Stage[^]]*\]//g; s/^ *//' |
      grep -E 'training rows|fitted|validation MAE|best|done|rror|xception'
  done
done
