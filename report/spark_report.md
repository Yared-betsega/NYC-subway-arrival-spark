# Training Subway Arrival Models on Six Months of Data with Apache Spark

CISC 5950 Big Data Computing, Final Exam, Practical Project\
Yared Tsegaye Gizaw\
Slides: <https://yared-betsega.github.io/NYC-subway-arrival-spark/>\
Code: <https://github.com/Yared-betsega/NYC-subway-arrival-spark>

## 1. Goal

In my Deep Learning final project, my partner and I predicted NYC subway arrival times more accurately than the MTA's countdown clocks. Our gradient-boosted tree model there, B2, was trained with scikit-learn [1] on one week of data, which fits easily in one machine's memory. For this project I moved that model to **Apache Spark** [2] and its machine-learning library MLlib [3], wrote the job in **Scala**, and trained it on up to six months of history, 3.5 times as many rows. The questions are about computing at scale:

- How does Spark divide the work of reading, preparing and training on this data, and where does the time go?
- How do run time and memory grow when the data grows, and when cores are added?
- Does the extra data pay for its cost in better predictions?

The machine-learning side (inputs, target, model settings) is kept the same as in the Deep Learning project and is described only briefly here.

## 2. Tool and environment

| | |
|---|---|
| Tool | Apache Spark with MLlib (`GBTRegressor`, gradient-boosted regression trees) |
| Spark | 4.3.0, installed with Homebrew (`brew install apache-spark`) |
| Language | Scala 2.13.18 (bundled with Spark), on OpenJDK 21.0.13 |
| Mode | `local[*]`: one machine, driver and executors in one JVM, 16 GB memory |
| Machine | MacBook Pro, Apple M5 Pro (6 performance + 12 efficiency cores), 24 GB RAM, macOS 27.2 |
| Scoring | `score.py` from the Deep Learning project, unchanged (Python 3.9, pandas, pyarrow) |

The whole job is one Scala script, `spark/SubwayGBT.sc`, run through `spark-shell`; it is in the project repository with the other scripts and all results (Section 8). Environment variables choose the amount of history, the number of trees and the number of cores, so the same script ran every experiment. Section 8 gives the exact commands.

## 3. Data

The rows come from my Deep Learning project [6]. They are built from two public sources: the arrival-time archive at subwaydata.nyc [5] (May to October 2026), and the MTA's live GTFS-Realtime feeds [4], which we recorded every 30 seconds for three weeks in November. The live feeds also hold the MTA's own countdown predictions, which serve as the competitor.

One row is one train, one later stop on its route, and one moment *p* at which a prediction is made. It has 30 or 31 columns: keys, 23 inputs, and the label, which is how much longer than usual the train will take to reach that stop. The data is stored as four files in Parquet [7], a compressed, column-oriented format:

| File | Period | Rows | MB | Row groups | Role |
|-----------------|-----------------|----------:|-----:|-----------:|-----------------------|
| `history.parquet` | May 1 – Oct 30 | 7,783,565 | 299 | 183 (daily) | added history |
| `train.parquet` | Oct 31 – Nov 7 | 3,162,329 | 129 | 4 | training week |
| `val.parquet` | Nov 8 – 14 | 2,826,215 | 115 | 3 | validation |
| `test.parquet` | Nov 15 – 21 | 2,814,679 | 110 | 8 | test, scored once |

The history file is itself a sample: 15% of the trips, with one prediction moment every 15 minutes. Without that sampling it would be several times larger (Section 5.4).

The four training sets are the training week plus the most recent 0, 30, 91 or 183 days of history. Every history window ends on Oct 30, so no model sees the validation or test weeks.

## 4. How the Spark job runs

Spark evaluates DataFrame code lazily [8]. Operations such as `select`, `where`, `unionByName` and `withColumn` only add steps to a plan. Nothing is read until an action, such as `count`, `fit` or `write`, asks for a result. The job therefore runs in a few large passes over the data. Times are for the 6-month model:

| Step | Spark operations | What happens | Time |
|---------|---------------------------|---------------------------------------------------|----------:|
| Read | `read.parquet`, `select`, `where` | Builds a plan only. Spark reads just the columns it needs and pushes the history-window filter down to the Parquet reader (below). | – |
| Prepare | `unionByName`, `withColumn`, `StringIndexer`, `VectorAssembler` | Fills gaps with 0 and adds 15 "missing" flags, turns route and direction into category indexes, and packs the 38 inputs into one vector per row. | – |
| Cache | `cache`, `count` | The first full pass. Reads, prepares and keeps the training rows in memory as 36 partitions. | 8 s |
| Train | `GBTRegressor.fit` | 300 trees, about 1,800 passes over the cached rows (below). | 1,390 s |
| Validate | `evaluateEachIteration` | One pass over the validation week, giving the error after each of the 300 trees. The best number of trees is kept. | 200 s |
| Write | UDF, `coalesce(1)`, `write.parquet` | Predicts the validation and test weeks and writes one Parquet file each for the scorer. (Time shown with Validate.) | |

**Reading less.** Parquet stores each column separately and splits the file into row groups, each labelled with the smallest and largest value of every column. The history file is sorted by date with one row group per day. Spark asks for 28 of the 31 columns, so the other 3 are never read. It also passes the history-window filter on *p* down to the reader, which compares the window with each day's labels and skips the days outside it without opening them. Figure 1 shows both savings for the 1-month model, which reads 31 of the 183 days.

![Figure 1. How Parquet lets Spark read less: only 28 of the 31 columns, and, for the 1-month model, only 31 of the 183 daily row groups.](figures/parquet.png){width=100%}

**Partitions.** Spark stores a dataset as partitions, each processed by one task [9]. It split the training week into 18 partitions, matching the 18 cores. A union keeps the partitions of both inputs, so the runs with history have 36, and each pass runs as two waves of 18 tasks.

**How MLlib trains on partitioned data.** Boosting is sequential [10]: each tree is fit to the errors the earlier trees left, so the 300 trees cannot be built at the same time. The parallel work happens inside each tree, following the level-by-level method of PLANET [11] as implemented in MLlib [12] (Figure 2):

![Figure 2. One tree level in MLlib. Each task fills small tables from its own partition (6 of 36 shown), `reduceByKey` merges them, and the driver picks the best split for every node.](figures/fit.png){width=100%}

1. Before training, MLlib sorts every input value into one of at most 128 bins.
2. For each level of a tree, every task takes one partition of the cached rows. It finds the tree node each row falls into, and adds the row's error to a small table of sums per node, input and bin.
3. `reduceByKey` merges these tables across partitions. This is a shuffle, but only the tables move, not the rows. The best split for each node is chosen from the merged table, and the driver collects the splits and grows the tree by one level.

A tree of depth 6 needs six such passes, so the 300 trees make about 1,800 passes over the cached rows. Because only the small tables travel between machines, the same method works on a cluster. The step on the driver, though, is serial, and more cores do not shorten it.

**Model settings** follow B2: depth 6, learning rate 0.1, at least 200 rows per leaf, and the number of trees chosen on the validation week. Two choices differ from B2 because of MLlib, both made on the validation week: squared loss instead of absolute loss (Section 7), and training labels capped at ±600 s.

## 5. Results

### 5.1 More data: time and memory

| Model | Training rows | Partitions | Cached in memory | Fit, 300 trees | Whole run |
|------------|---------:|----:|--------:|---------:|--------:|
| Spark_week | 3.16 M | 18 | 1.08 GB | 348 s | 539 s |
| Spark_1mo | 4.46 M | 36 | 1.52 GB | 577 s | 774 s |
| Spark_3mo | 7.05 M | 36 | 2.39 GB | 990 s | 1,199 s |
| Spark_6mo | 10.94 M | 36 | 3.70 GB | 1,390 s | 1,595 s |

Memory grows exactly with the rows, at 340 bytes per row. Cached data is about 8.5 times larger than the same rows in Parquet (3.70 GB against 428 MB). Parquet stores each column compressed, while the cache holds 38 uncompressed 8-byte numbers per row in a feature vector.

Fit time grows a little faster than the data: 3.5 times the rows took 4.0 times as long. The rest of the run (preparing, validating and writing predictions) took a near-fixed 190 to 210 s. That is 35% of the one-week run but only 13% of the six-month run. Overhead dominates small jobs, and larger jobs spread it out.

### 5.2 More cores

The same job (fitting 10 trees on the 1-month data, 4.46 million rows) with different numbers of cores:

| Cores | 1 | 2 | 4 | 8 | 18 |
|---|---:|---:|---:|---:|---:|
| Fit time (s) | 38.7 | 23.7 | 15.0 | 12.6 | 14.0 |
| Speedup | 1.0× | 1.6× | 2.6× | 3.1× | 2.8× |
| Partitions | 4 | 5 | 8 | 16 | 36 |

The number of partitions was not fixed. When Spark reads Parquet, it cuts the files into roughly as many pieces as there are cores, so runs with fewer cores had fewer, larger partitions. Every run had at least as many partitions as cores, so no core was left without work.

The speedup stops at about 3× (Figure 3). Amdahl's law [13] explains most of it. If a share *s* of the work cannot run in parallel, *n* cores give a speedup of at most 1 / (*s* + (1 − *s*) / *n*). The measured points fit *s* of about 0.2: about a fifth of the time goes to work on the driver, such as choosing splits, starting each pass and collecting results. No number of cores could make this job more than about 5 times faster. Going from 8 to 18 cores was slower, because the extra 10 are efficiency cores, and more tasks also mean more coordination.

![Figure 3. Fit time of the same job on 1 to 18 cores, with the number of partitions in brackets. The dashed line is Amdahl's law with 20% serial work.](figures/speed.png){width=72%}

### 5.3 Did the extra data pay off?

Test-week mean absolute error (MAE) in seconds, on the same 2,808,955 rows for every model:

| Model | Training rows | Test MAE [95% CI] | vs. MTA |
|------------------------------------------|--------:|-----------------:|-------:|
| MTA countdown clock | – | 84.6 [84.2, 85.0] | |
| Typical travel time only | – | 81.0 [80.5, 81.7] | −3.6 |
| **Spark_week** | 3.16 M | 63.8 [63.4, 64.3] | −20.8 |
| **Spark_1mo** | 4.46 M | 63.5 [63.2, 64.0] | −21.0 |
| **Spark_3mo** | 7.05 M | 63.4 [63.0, 63.9] | −21.2 |
| **Spark_6mo** | 10.94 M | 63.3 [62.9, 63.8] | −21.3 |
| B2 (scikit-learn, Deep Learning project) | 3.16 M | 60.9 | −23.7 |
| M2a (best deep model, Deep Learning project) | 3.16 M | 55.9 | −28.7 |

Every Spark model beats the MTA by about 21 s, or 25%. More history helps, but very little: six months instead of one week lowers the error by 0.5 s (0.8%), at the cost of 4 times the training time and 3.4 times the memory. The gain comes from predictions 2 to 20 minutes ahead. At 20 to 30 minutes ahead the error rose slightly, from 94.0 to 95.4 s, probably because the archive's arrival times are less exact than the live feed's and describe the subway as it ran months earlier. The Spark models trail B2 by 2.5 s, which comes from the loss function MLlib forced (Section 7), not from the data.

### 5.4 Spark against a single-machine library

At this size, Spark is the slower tool. B2's scikit-learn fit 500 trees on the same 3.16 million rows in 77 s, on a different machine, while Spark needed 348 s for 300 trees. A distributed engine pays for planning, coordinating about 1,800 passes and starting tasks, and the gain only shows when the data outgrows one machine.

That point is not far off. The history file is a 15% sample of trips. Using every trip would give at least 52 million history rows and, at the measured 340 bytes per row, about 19 GB of cached data (Figure 4). That is well beyond the roughly 9 GB a 16 GB Spark driver sets aside for cached data [14], and close to the machine's 24 GB. scikit-learn needs the whole table in memory as one array and would fail. Spark's `cache` keeps what fits in memory and spills the rest to disk [9]. The same script would run on a cluster with only the master URL and the data paths changed, and the work per core would shrink as machines are added.

![Figure 4. Cached training data against Spark's cache space and the machine's memory. The full-archive bar is an estimate.](figures/scale.png){width=62%}

## 6. Conclusion

Spark handled the full job (reading 650 MB of Parquet, preparing 11 million rows and training 300 trees) on one machine, with run time and memory growing in step with the data. The rules from class showed up clearly. Lazy evaluation turned the script into a few large passes. Filter pushdown let the reader skip whole days of history, and only small histogram tables moved during the shuffles. Amdahl's law capped the gain from extra cores at about 3×, because roughly a fifth of the work runs on the driver. The six months of extra data cut the error by only 0.5 s, so for this problem one recent week already holds most of what the trees can learn. Spark's value here is that the same code would keep working when the data no longer fits on one machine, which at full sampling it would not.

## 7. Experience with Spark and Scala

**What worked well:**

- **The DataFrame API.** Reading Parquet, filtering time windows, appending the history to the training week and building 38 inputs took a few lines of Scala. Lazy plans meant I never wrote intermediate files.
- **Caching.** `cache` followed by `count` made the roughly 1,800 passes over the training data (300 trees × 6 levels) run from memory. Each run printed the cached size, so memory use was easy to watch.
- **Predictable cost.** Time and memory grew in step with the rows, so I could estimate each run's length from a small test.
- **One script, many runs.** Driving `spark-shell -i` with environment variables kept every experiment, from the 10-tree speed test to the 6-month model, in the same code.

**What was difficult:**

- **Closures must be serializable.** Spark sends every function used on the data to the tasks. My prediction function, defined at the top level of `spark-shell`, failed with "Task not serializable", because it captured the whole script, including the Spark session. Moving it into a small function, so that it captured only the trees, fixed it.
- **Writing one output file.** Spark writes a folder of part files, one per partition. To produce the single file the scorer expects, I used `coalesce(1)`, then renamed and cleaned up the files with the Hadoop `FileSystem` API.
- **Gaps in MLlib.** Its absolute-error loss fits each tree to the sign of the error and never re-fits the leaf values, so a tree moves a prediction by at most 0.1 s. On a 5% sample it barely trained (70.5 → 70.3 s, against 66.3 s with squared loss), so I used squared loss. Built-in early stopping quit after 1 to 17 trees, and a fitted model cannot be cut to fewer trees. I fitted 300 trees, chose the best number from `evaluateEachIteration`, and summed the first *k* trees myself.
- **Limits of one machine.** Parallel speedup stopped at 3×, and the efficiency cores slowed the job down.

I would choose Spark for a multi-year archive or a real cluster, and a single-machine library for data that fits in memory, as this data still does.

## 8. How to reproduce

All code, logs and results are in the project repository, <https://github.com/Yared-betsega/NYC-subway-arrival-spark>. The tag `v1.0` marks the version used for this report.

1. **Get the code:** `git clone --branch v1.0 https://github.com/Yared-betsega/NYC-subway-arrival-spark.git`, then run everything from that folder.
2. **Install Spark** (brings Java 21): `brew install apache-spark`
3. **Set up Python for the scorer:** `python3 -m venv .venv && .venv/bin/pip install pandas pyarrow numpy`
4. **Try the sample (optional, about 5 minutes).** The repository includes `sample_data/rows/`, a small sample of the four data files: every row of about 1 in 100 trains, 6 MB in total, with the same columns and layout as the full data. After `export DATA=sample_data RESULTS=sample_data/results LOGS=sample_data/logs`, the commands in steps 8 and 10 run unchanged on the sample and write all output inside `sample_data/`. The sample only shows that the code runs. Its errors and times do not match this report.
5. **Get the full data.** The full data is not in the repository because of its size (about 650 MB). Build `history.parquet`, `train.parquet`, `val.parquet` and `test.parquet` with `countdown/rows.py` from the Deep Learning repository [6], and put them in `data/rows/`. Use a new terminal, so the sample settings from step 4 are not set.
6. **One run.** Every run is the script `spark/SubwayGBT.sc`, with settings passed as environment variables. `run.sh` wraps the command. For example, the 6-month model:

    ```
    HISTORY_DAYS=183 TREES=300 CLIP=600 NAME=Spark_6mo ./run.sh
    ```

    which runs

    ```
    spark-shell --master "local[*]" --driver-memory 16g \
      --conf spark.sql.shuffle.partitions=72 -i spark/SubwayGBT.sc
    ```

    | Variable | Meaning | Default |
    |----------------|------------------------------------------------------------|---------|
    | `HISTORY_DAYS` | days of history added before the training week | 0 |
    | `TREES` | trees to fit; the best number on the validation week is kept | 300 |
    | `CLIP` | cap on training labels, in seconds (0 = none) | 0 |
    | `LOSS` | `squared` or `absolute` | squared |
    | `SAMPLE` | fraction of training rows used | 1.0 |
    | `NAME` | model name, used for the output files | – |
    | `PREDICT` | 1 = write predictions; 0 = only fit and time | 1 |
    | `CORES` | cores Spark may use (`local[n]`), read by `run.sh` | all |
    | `DATA` | data folder, holding `rows/` and `preds/` | `data` |
    | `RESULTS`, `LOGS` | folders for result files and logs | `results`, `logs` |

7. **Choosing the settings** (validation week only): `HISTORY_DAYS=0` with `CLIP=0` and with `CLIP=300`; then the loss test, `HISTORY_DAYS=30 SAMPLE=0.05 TREES=30 CLIP=600` with `LOSS=absolute` and with `LOSS=squared`.
8. **Final models:** `./run_all.sh` fits `Spark_week`, `Spark_1mo`, `Spark_3mo` and `Spark_6mo` (`TREES=300 CLIP=600`, `HISTORY_DAYS` = 0, 30, 91 and 183; about 70 minutes in total). The log shows the partitions, cached size and fit time. Predictions go to `data/preds/{val,test}/`, and a summary line per run goes to `results/runs.csv`.
9. **Core scaling:** `./speed_test.sh` fits 10 trees on the 1-month data with 1, 2, 4, 8 and 18 cores and writes the fit times to `results/speed.csv`.
10. **Score:** `.venv/bin/python score.py test --boot 200`.

Seeds are fixed (42), so repeated runs should give the same results, up to small floating-point differences.

## References

[1] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[2] M. Zaharia et al., "Apache Spark: A unified engine for big data processing," *Communications of the ACM*, vol. 59, no. 11, pp. 56–65, 2016.

[3] X. Meng et al., "MLlib: Machine learning in Apache Spark," *Journal of Machine Learning Research*, vol. 17, no. 34, pp. 1–7, 2016.

[4] Metropolitan Transportation Authority, "MTA real-time data feeds (GTFS-Realtime)." [Online]. Available: https://api.mta.info

[5] subwaydata.nyc, "Historical NYC subway arrival data." [Online]. Available: https://subwaydata.nyc

[6] Y. T. Gizaw et al., "NYC subway arrival prediction," Deep Learning final project, GitHub repository, 2026. [Online]. Available: https://github.com/Yared-betsega/NYC-subway-arrival-prediction

[7] The Apache Software Foundation, "Apache Parquet documentation." [Online]. Available: https://parquet.apache.org/docs/

[8] M. Armbrust et al., "Spark SQL: Relational data processing in Spark," in *Proc. ACM SIGMOD International Conference on Management of Data*, 2015, pp. 1383–1394.

[9] M. Zaharia et al., "Resilient distributed datasets: A fault-tolerant abstraction for in-memory cluster computing," in *Proc. 9th USENIX Symposium on Networked Systems Design and Implementation (NSDI)*, 2012.

[10] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *The Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.

[11] B. Panda, J. S. Herbach, S. Basu and R. J. Bayardo, "PLANET: Massively parallel learning of tree ensembles with MapReduce," *Proc. VLDB Endowment*, vol. 2, no. 2, pp. 1426–1437, 2009.

[12] The Apache Software Foundation, "Classification and regression: Gradient-boosted tree regression," Spark MLlib documentation. [Online]. Available: https://spark.apache.org/docs/latest/ml-classification-regression.html

[13] G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," in *Proc. AFIPS Spring Joint Computer Conference*, 1967, pp. 483–485.

[14] The Apache Software Foundation, "Tuning Spark: Memory management overview," Spark documentation. [Online]. Available: https://spark.apache.org/docs/latest/tuning.html
