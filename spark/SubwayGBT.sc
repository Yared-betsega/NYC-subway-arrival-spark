// =====================================================================================
// Spark MLlib gradient-boosted trees for NYC subway arrival times
// =====================================================================================
//
// Same task, rows, inputs and target as model B2 in the Deep Learning project:
//   y = actual travel time - typical travel time ("base")
//   predicted arrival = t + base + predicted y
// What changes here is the training data: the training week plus the last HISTORY_DAYS
// days of history.
//
// Run with spark-shell (see run.sh). Settings come from environment variables:
//   HISTORY_DAYS  days of history before Oct 31 to add to the training week (0 = week only)
//   TREES         trees to fit; the best number (lowest validation-week error) is kept
//   LOSS          squared (default) or absolute (only to show why absolute is not used)
//   CLIP          cap training labels y at +-CLIP seconds (0 = no cap); never on val or test
//   SAMPLE        fraction of training rows to use (1.0 = all; smaller for quick tests)
//   NAME          model name; predictions go to data/preds/<split>/<NAME>.parquet
//   PREDICT       1 (default) writes val and test predictions; 0 only fits and times
//   DATA          data folder (default "data"), holding rows/{history,train,val,test}.parquet
//   RESULTS       folder for runs.csv, speed.csv and the error curves (default "results")

import java.time.{LocalDate, ZoneId}
import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler}
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.ml.regression.{DecisionTreeRegressionModel, GBTRegressor}
import org.apache.spark.sql.{Column, DataFrame, SparkSession}
import org.apache.spark.sql.functions._


// -------------------------------------------------------------------------------------
// 1. Settings
// -------------------------------------------------------------------------------------

val data_folder              = sys.env.getOrElse("DATA", "data")
val results_folder           = sys.env.getOrElse("RESULTS", "results")
val history_days             = sys.env.getOrElse("HISTORY_DAYS", "0").toInt
val max_trees                = sys.env.getOrElse("TREES", "300").toInt
val loss_type                = sys.env.getOrElse("LOSS", "squared")
val label_cap_seconds        = sys.env.getOrElse("CLIP", "0").toDouble
val sample_fraction          = sys.env.getOrElse("SAMPLE", "1.0").toDouble
val model_name               = sys.env.getOrElse("NAME", s"GBT_${history_days}d")
val should_write_predictions = sys.env.getOrElse("PREDICT", "1") == "1"

// spark-shell has already started Spark; getOrCreate() returns that same session.
// (Writing it out also lets the editor know what "spark" is.)
val spark = SparkSession.builder().getOrCreate()
spark.sparkContext.setLogLevel("WARN")
val run_start_time = System.nanoTime


// -------------------------------------------------------------------------------------
// 2. Small helper functions
// -------------------------------------------------------------------------------------

// Seconds passed since a start time taken with System.nanoTime
def seconds_since(start_time: Long): Double = {
  (System.nanoTime - start_time) / 1e9
}

// Add one line to the end of a text file (creates the file if needed)
def append_line(file_name: String, line: String): Unit = {
  val writer = new java.io.FileWriter(file_name, true)
  writer.write(line + "\n")
  writer.close()
}

// Write a whole text file, replacing what was there
def write_text_file(file_name: String, text: String): Unit = {
  val writer = new java.io.FileWriter(file_name, false)
  writer.write(text)
  writer.close()
}


// -------------------------------------------------------------------------------------
// 3. Columns
// -------------------------------------------------------------------------------------

// The numeric inputs: B2's feature list, then the train's delay over the last 1 to 8 segments
val numeric_inputs = Seq(
  "base", "n_stops", "elapsed", "overdue", "hour", "weekend",
  "dev1", "dev3", "gap",
  "ahead_dev", "ahead_pace", "ahead_frac", "ahead_since",
  "sd1", "sd2", "sd3", "sd4", "sd5", "sd6", "sd7", "sd8"
)

// Columns that identify a row (the scorer joins predictions on these)
val key_columns = Seq("trip", "p", "stop_id_b")

// Everything the job reads: keys, last-stop time t, label y, the two categories, the inputs.
// Parquet is stored by column, so Spark reads only these 28 columns from the files.
val columns_to_read = key_columns ++ Seq("t", "y", "route", "direction") ++ numeric_inputs


// -------------------------------------------------------------------------------------
// 4. Read the data
// -------------------------------------------------------------------------------------

// Read one split (history, train, val or test), keeping only the columns we need.
// ": _*" passes the list of columns as separate arguments to select().
def read_split(split_name: String): DataFrame = {
  val file = s"$data_folder/rows/$split_name.parquet"
  val all_columns = spark.read.parquet(file)
  all_columns.select(columns_to_read.map(c => col(c)): _*)
}

// The training week starts Oct 31 at midnight, New York time (as Unix seconds).
// The history window is the HISTORY_DAYS days just before it, so it always ends on Oct 30.
val training_week_start = LocalDate.of(2026, 10, 31)
  .atStartOfDay(ZoneId.of("America/New_York"))
  .toEpochSecond
val history_window_start = training_week_start - history_days.toLong * 24 * 60 * 60

val training_week = read_split("train")

val training_rows_all =
  if (history_days == 0) {
    training_week
  } else {
    // Spark pushes this filter down to the Parquet reader, which skips days outside the window
    val history_in_window = read_split("history")
      .where(col("p") >= history_window_start && col("p") < training_week_start)
    training_week.unionByName(history_in_window)
  }

// For quick tests: keep only a random fraction of the training rows
val training_rows =
  if (sample_fraction < 1.0) training_rows_all.sample(false, sample_fraction, 42)
  else training_rows_all


// -------------------------------------------------------------------------------------
// 5. Missing values
// -------------------------------------------------------------------------------------
// Spark's trees cannot take missing values. For each input that has gaps, we add a 0/1
// "missing" flag column, then fill the gaps with 0.

// True when a value is missing (null or NaN)
def is_missing(column_name: String): Column = {
  col(column_name).isNull || isnan(col(column_name).cast("double"))
}

// Count the missing values of every input in the training week (one pass over the data)
val missing_count_columns = numeric_inputs.map(c => sum(when(is_missing(c), 1).otherwise(0)).as(c))
val missing_counts = training_week.select(missing_count_columns: _*).first()

// Only the inputs that actually have gaps get a flag
val inputs_with_gaps = numeric_inputs.filter(c => missing_counts.getAs[Long](c) > 0)
println(s"inputs with gaps (get a missing flag): ${inputs_with_gaps.mkString(", ")}")

def fill_missing_values(rows: DataFrame): DataFrame = {
  var result = rows

  // a) one 0/1 flag column per input with gaps, e.g. "gap_missing"
  for (c <- inputs_with_gaps) {
    result = result.withColumn(s"${c}_missing", when(is_missing(c), 1.0).otherwise(0.0))
  }

  // b) fill the gaps with 0, and store every input as a decimal number
  for (c <- numeric_inputs) {
    result = result.withColumn(c, when(is_missing(c), 0.0).otherwise(col(c).cast("double")))
  }

  // c) direction is stored as a number; the indexer below needs it as text
  result = result.withColumn("direction", col("direction").cast("string"))
  result
}

val training_rows_filled = fill_missing_values(training_rows)


// -------------------------------------------------------------------------------------
// 6. Feature vector
// -------------------------------------------------------------------------------------
// MLlib wants all inputs in one vector column called "features".
// Route and direction are categories: StringIndexer turns each value into an index and marks
// the column as a category, so the trees split on groups of routes, not on number order.
// A route never seen in training gets its own extra index ("keep").

val route_indexer = new StringIndexer()
  .setInputCol("route")
  .setOutputCol("route_index")
  .setHandleInvalid("keep")
  .fit(training_rows_filled)

val direction_indexer = new StringIndexer()
  .setInputCol("direction")
  .setOutputCol("direction_index")
  .setHandleInvalid("keep")
  .fit(training_rows_filled)

// 21 numeric inputs + 15 missing flags + 2 category indexes = 38 inputs
val missing_flag_columns = inputs_with_gaps.map(c => s"${c}_missing")
val model_inputs = numeric_inputs ++ missing_flag_columns ++ Seq("route_index", "direction_index")

val feature_assembler = new VectorAssembler()
  .setInputCols(model_inputs.toArray)
  .setOutputCol("features")

def add_feature_vector(rows: DataFrame): DataFrame = {
  val with_route_index = route_indexer.transform(rows)
  val with_both_indexes = direction_indexer.transform(with_route_index)
  feature_assembler.transform(with_both_indexes)
}


// -------------------------------------------------------------------------------------
// 7. Training data, cached in memory
// -------------------------------------------------------------------------------------

// The label is y, capped at +-CLIP seconds when CLIP > 0 (a few trains were held for hours)
val training_label =
  if (label_cap_seconds > 0) greatest(lit(-label_cap_seconds), least(lit(label_cap_seconds), col("y")))
  else col("y")

// Everything above only built a plan. count() is the first action: it reads the files,
// prepares the rows and keeps them in memory (cache), because training passes over them
// many times.
val training_data = add_feature_vector(training_rows_filled)
  .select(col("features"), training_label.as("label"))
  .cache()
val training_row_count = training_data.count()

val partition_count = training_data.rdd.getNumPartitions
val core_count = spark.sparkContext.defaultParallelism
val label_cap_text = if (label_cap_seconds > 0) s"+-$label_cap_seconds s" else "none"
println(f"training rows: $training_row_count%,d (history days: $history_days), inputs: ${model_inputs.size}, " +
  s"partitions: $partition_count, cores: $core_count, label cap: $label_cap_text " +
  f"(${seconds_since(run_start_time)}%.0f s)")

val cached_gigabytes = spark.sparkContext.getRDDStorageInfo.map(info => info.memSize).sum / 1e9
println(f"cached in memory: $cached_gigabytes%.2f GB")


// -------------------------------------------------------------------------------------
// 8. Train the gradient-boosted trees
// -------------------------------------------------------------------------------------
// Squared loss: Spark's "absolute" loss fits each tree to the sign of the error (+-1), so one
// tree moves a prediction by at most stepSize = 0.1 s. With errors of about a minute, that
// does not train (tested, see the report).

val gbt = new GBTRegressor()
  .setFeaturesCol("features")
  .setLabelCol("label")
  .setLossType(loss_type)
  .setMaxIter(max_trees)
  .setStepSize(0.1)            // learning rate
  .setMaxDepth(6)              // up to 64 leaves per tree; B2 allowed 63
  .setMinInstancesPerNode(200) // at least 200 rows per leaf, as B2
  .setMaxBins(128)             // each input is split into at most 128 bins
  .setSeed(42)

val fit_start_time = System.nanoTime
val model = gbt.fit(training_data)
val fit_seconds = seconds_since(fit_start_time)
val tree_count = model.getNumTrees
println(f"fitted $tree_count trees in $fit_seconds%.0f s (${fit_seconds / tree_count}%.2f s per tree)")

training_data.unpersist()   // free the memory


// -------------------------------------------------------------------------------------
// 9. Speed test only: log the fit time and stop
// -------------------------------------------------------------------------------------

if (!should_write_predictions) {
  append_line(s"$results_folder/speed.csv",
    s"$model_name,$history_days,$training_row_count,$tree_count,${f"$fit_seconds%.1f"},$core_count")
  System.exit(0)
}


// -------------------------------------------------------------------------------------
// 10. Choose the number of trees on the validation week
// -------------------------------------------------------------------------------------
// evaluateEachIteration gives the validation error after 1 tree, 2 trees, ... up to all of
// them. We keep the number of trees with the lowest error (B2 did the same).

val validation_data = add_feature_vector(fill_missing_values(read_split("val")))
  .select(col("features"), col("y").as("label"))
  .cache()

val validation_mae_by_trees = model.evaluateEachIteration(validation_data, "absolute")
val lowest_mae = validation_mae_by_trees.min
val best_tree_count = validation_mae_by_trees.indexOf(lowest_mae) + 1

// Print the error at a few tree counts
val tree_counts_to_show = Seq(1, 10, 25, 50, 100, 150, 200, 250, 300, best_tree_count, tree_count)
  .distinct
  .sorted
  .filter(n => n <= validation_mae_by_trees.length)
val shown_errors = tree_counts_to_show.map(n => f"$n: ${validation_mae_by_trees(n - 1)}%.2f")
println("validation MAE (s) by number of trees: " + shown_errors.mkString(", "))
println(f"best: $best_tree_count trees, validation MAE $lowest_mae%.2f s")

// Save the whole curve: one line per number of trees
var curve_text = "trees,val_mae\n"
for (i <- validation_mae_by_trees.indices) {
  curve_text += s"${i + 1},${validation_mae_by_trees(i)}\n"
}
write_text_file(s"$results_folder/curve_$model_name.csv", curve_text)


// -------------------------------------------------------------------------------------
// 11. Predict with the first best_tree_count trees
// -------------------------------------------------------------------------------------
// A boosted model predicts: sum over trees of (tree weight * tree prediction).
// MLlib cannot cut a fitted model down to fewer trees, so we add up the first trees ourselves
// in a UDF (a function Spark runs on every row).
//
// The UDF is built inside a function on purpose: Spark copies a UDF to every task, and
// a UDF defined at the top of spark-shell would drag the whole script with it and fail
// with "Task not serializable". Here it only carries the trees and their weights.

def make_prediction_udf(trees: Array[DecisionTreeRegressionModel], tree_weights: Array[Double]) = {
  udf((features: Vector) => {
    var total = 0.0
    for (i <- trees.indices) {
      total += tree_weights(i) * trees(i).predict(features)
    }
    total
  })
}

val best_trees = model.trees.take(best_tree_count)
val best_tree_weights = model.treeWeights.take(best_tree_count)
val predict_correction = make_prediction_udf(best_trees, best_tree_weights)

// Check: with all trees kept, our sum must equal Spark's own prediction
if (best_tree_count == tree_count) {
  val spark_vs_ours = model.transform(validation_data.limit(1000))
    .select(abs(col("prediction") - predict_correction(col("features"))))
    .collect()
  val largest_difference = spark_vs_ours.map(row => row.getDouble(0)).max
  require(largest_difference < 1e-6, s"tree sum differs from model.transform by $largest_difference")
}

validation_data.unpersist()


// -------------------------------------------------------------------------------------
// 12. Write predictions for the scorer
// -------------------------------------------------------------------------------------
// The scorer expects one Parquet file per split with: trip, p, stop_id_b, pred (Unix seconds).
// Spark always writes a folder of "part" files (one per partition), so we write a single part
// into a temporary folder and then move it to data/preds/<split>/<NAME>.parquet.

val file_system = FileSystem.get(spark.sparkContext.hadoopConfiguration)

def write_predictions(split_name: String): Unit = {
  val rows = add_feature_vector(fill_missing_values(read_split(split_name)))

  // predicted arrival = last-stop time t + typical time base + predicted correction
  val predicted_arrival = col("t").cast("double") + col("base") + predict_correction(col("features"))
  val predictions = rows.select(col("trip"), col("p"), col("stop_id_b"), predicted_arrival.as("pred"))

  val temp_folder = s"$data_folder/preds/$split_name/_tmp_$model_name"
  val final_file = s"$data_folder/preds/$split_name/$model_name.parquet"

  // coalesce(1) puts everything in one partition, so Spark writes one part file
  predictions.coalesce(1).write.mode("overwrite").parquet(temp_folder)

  // move that part file to its final name, then clean up
  val part_file = file_system.globStatus(new Path(s"$temp_folder/part-*.parquet"))(0).getPath
  file_system.delete(new Path(final_file), false)
  file_system.rename(part_file, new Path(final_file))
  file_system.delete(new Path(temp_folder), true)
  file_system.delete(new Path(s"$data_folder/preds/$split_name/.$model_name.parquet.crc"), false)
  println(s"wrote $final_file")
}

write_predictions("val")
write_predictions("test")


// -------------------------------------------------------------------------------------
// 13. Log the run: one line per run in results/runs.csv
// -------------------------------------------------------------------------------------

val total_seconds = seconds_since(run_start_time)
append_line(s"$results_folder/runs.csv",
  s"$model_name,$history_days,$label_cap_seconds,$training_row_count,$tree_count,$best_tree_count," +
  f"$fit_seconds%.1f,$lowest_mae%.3f,$core_count,$total_seconds%.1f")
println(f"done in $total_seconds%.0f s")
System.exit(0)
