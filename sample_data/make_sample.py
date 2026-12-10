"""Make the small sample in sample_data/rows/ from the full data in data/rows/.

Keeps every row of about 1 in 100 trains (chosen by a hash of the trip id, so the
choice is the same on every run). Each file keeps its columns, types and row groups,
so history.parquet still holds one row group per day and Spark can still skip days.

Usage:  .venv/bin/python sample_data/make_sample.py [fraction]     (default 0.01)
"""
import os, sys

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, '..', 'data', 'rows')
TARGET = os.path.join(HERE, 'rows')
FRACTION = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
BUCKETS = 10_000

os.makedirs(TARGET, exist_ok=True)
for split in ['history', 'train', 'val', 'test']:
    source = pq.ParquetFile(os.path.join(SOURCE, f'{split}.parquet'))
    path = os.path.join(TARGET, f'{split}.parquet')
    rows = 0
    with pq.ParquetWriter(path, source.schema_arrow, compression='zstd') as writer:
        for i in range(source.num_row_groups):              # one source row group -> one sample row group
            group = source.read_row_group(i)
            trip = pd.Series(group.column('trip').to_numpy(zero_copy_only=False))
            keep = (pd.util.hash_pandas_object(trip, index=False).to_numpy() % BUCKETS) < FRACTION * BUCKETS
            group = group.filter(pa.array(keep))
            writer.write_table(group)
            rows += group.num_rows
    print(f'{split:8s} {rows:>9,} rows  {source.num_row_groups:>3} row groups  {os.path.getsize(path) / 1e6:5.1f} MB')
