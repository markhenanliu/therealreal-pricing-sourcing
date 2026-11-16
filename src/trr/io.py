"""Loading helpers for raw and cleaned data."""

from pathlib import Path

import pandas as pd

from trr.config import INTERIM_DIR, RAW_DIR

CLEAN_FILE = INTERIM_DIR / "sales_clean.parquet"


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load all raw parquet parts as one DataFrame with `date` as datetime."""
    parts = sorted(raw_dir.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(
            f"No part-*.parquet files in {raw_dir}. See data/README.md for how to get the data."
        )
    df = pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_clean(path: Path = CLEAN_FILE) -> pd.DataFrame:
    """Load the cleaned sales table written by notebooks/02_data_quality.ipynb."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run notebooks/02_data_quality.ipynb first.")
    return pd.read_parquet(path)
