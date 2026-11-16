# Data

Nothing in `data/` is committed to git (see `.gitignore`). Each teammate keeps a local copy.

| Folder | Contents | Who writes it |
|---|---|---|
| `raw/` | The three original `part-0*.parquet` files from the course (Grips Intelligence crawl estimates). **Never edit.** | Copied once by hand |
| `interim/` | Cleaned, deduplicated sales table (`sales_clean.parquet`) | `notebooks/02_data_quality.ipynb` |
| `processed/` | Model-ready tables: title features, weekly series, scorecard | Feature and model notebooks |

## Getting the raw data

Download `sales_daily/` (The RealReal dataset) from the course site and copy the three parquet files into `data/raw/`:

```
data/raw/part-00.parquet
data/raw/part-01.parquet
data/raw/part-02.parquet
```

Then check it loads:

```bash
python -c "from trr.io import load_raw; print(load_raw().shape)"   # expect (3235839, 11)
```

See [`docs/data_dictionary.md`](../docs/data_dictionary.md) for column definitions and known quality issues.
