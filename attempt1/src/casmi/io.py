"""
I/O utilities: streaming parquet readers, batch iterators.
"""
from pathlib import Path
from typing import Iterator, Optional, List
import pyarrow.parquet as pq
import pandas as pd


def iter_train_batches(
    columns: List[str],
    batch_size: int = 100000,
    path: str = "data/raw/train.parquet",
) -> Iterator[pd.DataFrame]:
    """Iterate over train.parquet in batches, yielding pandas DataFrames."""
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=columns, batch_size=batch_size):
        yield batch.to_pandas()


def iter_test_batches(
    columns: List[str],
    batch_size: int = 100000,
    path: str = "data/raw/test.parquet",
) -> Iterator[pd.DataFrame]:
    """Iterate over test.parquet in batches, yielding pandas DataFrames."""
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=columns, batch_size=batch_size):
        yield batch.to_pandas()


def read_parquet_columns(
    path: str,
    columns: List[str],
) -> pd.DataFrame:
    """Read specific columns from a parquet file into a DataFrame."""
    return pq.read_table(path, columns=columns).to_pandas()


def get_train_row_count(path: str = "data/raw/train.parquet") -> int:
    """Get total row count of train.parquet without loading data."""
    pf = pq.ParquetFile(path)
    return pf.metadata.num_rows


def get_train_row_groups(path: str = "data/raw/train.parquet") -> int:
    """Get number of row groups in train.parquet."""
    pf = pq.ParquetFile(path)
    return pf.num_row_groups


def get_test_row_count(path: str = "data/raw/test.parquet") -> int:
    """Get total row count of test.parquet."""
    pf = pq.ParquetFile(path)
    return pf.metadata.num_rows


def write_parquet(df: pd.DataFrame, path: str) -> None:
    """Write DataFrame to parquet, creating parent directories."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def write_manifest(manifest: dict, path: str) -> None:
    """Write JSON manifest."""
    import json
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)


def read_manifest(path: str) -> dict:
    """Read JSON manifest."""
    import json
    with open(path, "r") as f:
        return json.load(f)