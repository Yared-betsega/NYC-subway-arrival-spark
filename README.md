# Six Months of Subway Data on Apache Spark

Final project for CISC 5950 Big Data Computing, Fordham University, Fall 2026.
Yared Tsegaye Gizaw.

In my Deep Learning project we predicted NYC subway arrival times better than the MTA's countdown clocks. One of the models, B2, was gradient-boosted trees in scikit-learn, trained on one week of data. This project moves that model to Apache Spark MLlib (`GBTRegressor`), written in Scala, and trains it on the training week plus 0, 1, 3 or 6 months of history.

It answers three questions:

1. How does Spark divide reading, preparing and training, and where does the time go?
2. How do time and memory grow with more data and with more cores?
3. Does six months of history pay for its cost in better predictions?

- **Slides:** https://claude.ai/artifact/Pkr4jQtV78KBaLrLcRuVgy (also `slides/index.html`, opens in any browser)
- **Report:** [`spark_project_report.pdf`](spark_project_report.pdf) (also `.docx`)

## Main results

| | Training week | + 6 months |
|---|---:|---:|
| Training rows | 3.16 M | 10.94 M |
| Cached in memory | 1.08 GB | 3.70 GB |
| Fit time, 300 trees | 348 s | 1,390 s |
| Test error (MAE) | 63.8 s | 63.3 s |

- 3.5× the rows took 4× the training time and 3.4× the memory.
- All Spark models beat the MTA clock (84.6 s) by about 25%. Six months of history improved the error by only 0.5 s.
- More cores helped only up to about 3×. The timings fit Amdahl's law with about 20% serial work on the driver.

## Files

| Path | What it is |
|---|---|
| `spark/SubwayGBT.sc` | The whole Spark job, one Scala script run with `spark-shell -i` |
| `spark/project.scala` | Editor only: tells VS Code (Metals) the Scala and Spark versions |
| `run.sh` | Runs the script once; settings come from environment variables |
| `run_all.sh` | The four final models (week, 1, 3 and 6 months) |
| `speed_test.sh` | The same small job on 1, 2, 4, 8 and 18 cores |
| `score.py` | Scorer from the Deep Learning project |
| `results/` | Run summaries, speed test, validation curves, test scores |
| `logs/` | Log of every run |
| `report/` | Report source (Markdown) and the script that builds the .docx and .pdf |
| `slides/index.html` | The presentation |

## How to run

You need Spark 4.x (`brew install apache-spark`, which brings Java 21).

The data is not in this repository (about 650 MB). Build `history.parquet`, `train.parquet`, `val.parquet` and `test.parquet` with `countdown/rows.py` from the Deep Learning repository, https://github.com/Yared-betsega/NYC-subway-arrival-prediction, and put them in `data/rows/`.

```bash
# one model: training week + 6 months of history
HISTORY_DAYS=183 TREES=300 CLIP=600 NAME=Spark_6mo ./run.sh

# all four final models (about 70 minutes)
./run_all.sh

# core scaling test
./speed_test.sh

# score the test week
python3 -m venv .venv && .venv/bin/pip install pandas pyarrow numpy
.venv/bin/python score.py test --boot 200
```

Section 8 of the report lists every step and setting.
