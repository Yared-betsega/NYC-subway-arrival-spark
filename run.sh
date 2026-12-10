#!/usr/bin/env bash
# Runs spark/SubwayGBT.sc once with the settings given as environment variables (see the top of that file).
# Example:  HISTORY_DAYS=30 TREES=300 ./run.sh
# Needs Spark 4.x (brew install apache-spark). Output goes to the terminal and to logs/<NAME>.log.
set -euo pipefail
cd "$(dirname "$0")"
command -v spark-shell >/dev/null || eval "$(/opt/homebrew/bin/brew shellenv)"
command -v spark-shell >/dev/null || { echo "spark-shell not found: brew install apache-spark" >&2; exit 1; }

export NAME=${NAME:-GBT_${HISTORY_DAYS:-0}d}
CORES=${CORES:-*}
mkdir -p logs results data/preds/val data/preds/test
spark-shell --master "local[$CORES]" --driver-memory "${MEMORY:-16g}" \
    --conf spark.sql.shuffle.partitions=72 \
    -i spark/SubwayGBT.sc 2>&1 | grep -v -E '^scala>|^\s*$|WARN|NativeCodeLoader' | tee "logs/$NAME.log"
