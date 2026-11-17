"""Cleaning rules for the raw sales table (used by notebooks/02_data_quality.ipynb).

The cleaned table keeps every raw column unchanged and only adds columns, so code
written against the raw schema (e.g. Track B's ``trr.pricing.load_pricing_sample``)
reads ``data/interim/sales_clean.parquet`` without changes.

Added columns
-------------
brand_clean               ``brand_slug`` stripped and lowercased; generic jewelry words
                          -> "unbranded"; missing or empty -> "unknown" (same rule as
                          Track B's ``prepare_pricing_data``).
valid_price               ``price_usd`` is present and > 0 (pricing models use only these).
in_broken_window          Sale date falls inside the Feb-Apr 2026 broken window.
is_isolated_abnormal_day  Sale date is abnormal by the same rule but outside the window
                          (e.g. one-day crawl spikes or dips elsewhere in the data).

The broken-window rule (docs/PROPOSAL.md, section 2): a day is abnormal if it is
missing, or if its deduplicated row count is below 50% or above 200% of the rolling
28-day median. Abnormal days fewer than 7 days apart are merged into clusters; the
window runs from the first to the last day of the clusters that touch Feb-Apr 2026.
The detected window is stored in ``broken_window.json`` next to this module, because
``trr.config`` is shared with other tracks and is not edited here.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from trr.config import BROKEN_WINDOW, GENERIC_BRAND_SLUGS

BROKEN_WINDOW_FILE = Path(__file__).with_name("broken_window.json")

# Period in which the broken window is searched for (docs/PROPOSAL.md, section 2).
WINDOW_SEARCH_PERIOD = (pd.Timestamp("2026-02-01"), pd.Timestamp("2026-04-30"))

# Parameters of the abnormal-day rule.
ROLLING_DAYS = 28
LOW_RATIO = 0.5
HIGH_RATIO = 2.0
MAX_GAP_DAYS = 7


# --------------------------------------------------------------------------- rows


def dedupe_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per ``listing_id``: the earliest sale date.

    Ties on the same date keep the row that comes first in the input. This matches
    Track B's ``prepare_pricing_data`` (sort by listing_id, date; keep first). The
    result is sorted by date, then numeric listing ID.
    """
    out = df.sort_values(["listing_id", "date"], kind="stable").drop_duplicates("listing_id")
    order = pd.to_numeric(out["listing_id"], errors="coerce")
    out = out.assign(_order=order).sort_values(["date", "_order"], kind="stable")
    return out.drop(columns="_order").reset_index(drop=True)


def clean_brand(brand_slug: pd.Series) -> pd.Series:
    """Normalise ``brand_slug`` into ``brand_clean`` (same rule as Track B).

    Missing or blank -> "unknown"; generic jewelry words (``GENERIC_BRAND_SLUGS``)
    -> "unbranded"; everything else stripped and lowercased.
    """
    brand = brand_slug.fillna("unknown").astype(str).str.strip().str.lower()
    brand = brand.mask(brand.eq(""), "unknown")
    return brand.mask(brand.isin(GENERIC_BRAND_SLUGS), "unbranded")


# --------------------------------------------------------------------------- days


def daily_counts(df: pd.DataFrame) -> pd.Series:
    """Rows per calendar day, with days that have no rows filled as 0."""
    counts = df.groupby(df["date"].dt.normalize()).size()
    full = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    return counts.reindex(full, fill_value=0).rename("n_rows").rename_axis("date")


def flag_abnormal_days(
    counts: pd.Series,
    rolling_days: int = ROLLING_DAYS,
    low: float = LOW_RATIO,
    high: float = HIGH_RATIO,
) -> pd.DataFrame:
    """Apply the abnormal-day rule to a daily count series.

    The rolling median is centred on each day and ignores missing days (count 0),
    so a run of missing days does not drag the reference level down. At the edges
    of the data at least half a window of observed days is required.
    """
    observed = counts.where(counts > 0)
    median = observed.rolling(rolling_days, center=True, min_periods=rolling_days // 2).median()
    ratio = counts / median
    out = pd.DataFrame({"n_rows": counts, "rolling_median": median, "ratio": ratio})
    out["is_missing"] = counts.eq(0)
    out["is_abnormal"] = out["is_missing"] | ratio.lt(low) | ratio.gt(high)
    return out


def find_broken_window(
    abnormal_days: pd.DatetimeIndex | pd.Series,
    search_period: tuple[pd.Timestamp, pd.Timestamp] = WINDOW_SEARCH_PERIOD,
    max_gap_days: int = MAX_GAP_DAYS,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (first, last) day of the broken window, both inclusive.

    Abnormal days fewer than ``max_gap_days`` apart form one cluster. Every cluster
    with at least one day inside ``search_period`` belongs to the window, so a
    cluster crossing the period's edge is kept whole.
    """
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(abnormal_days).normalize().unique()))
    if days.empty:
        raise ValueError("No abnormal days given")
    new_cluster = days.to_series().diff().dt.days.fillna(max_gap_days).ge(max_gap_days)
    cluster_id = new_cluster.cumsum()
    start, end = (pd.Timestamp(d) for d in search_period)
    in_period = (days >= start) & (days <= end)
    hit = set(cluster_id[in_period])
    if not hit:
        raise ValueError(f"No abnormal days between {start.date()} and {end.date()}")
    members = days[cluster_id.isin(hit).to_numpy()]
    return members.min(), members.max()


def save_broken_window(
    window: tuple[pd.Timestamp, pd.Timestamp],
    path: Path = BROKEN_WINDOW_FILE,
    **metadata,
) -> None:
    """Write the window (and any notes, e.g. rule parameters) to JSON."""
    record = {"start": str(window[0].date()), "end": str(window[1].date()), **metadata}
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")


def load_broken_window(path: Path = BROKEN_WINDOW_FILE) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Read the broken window written by notebook 02 (inclusive start and end).

    Falls back to the provisional ``trr.config.BROKEN_WINDOW`` with a warning if the
    JSON file does not exist yet.
    """
    if not Path(path).exists():
        warnings.warn(
            f"{path} not found; using provisional trr.config.BROKEN_WINDOW. "
            "Run notebooks/02_data_quality.ipynb.",
            stacklevel=2,
        )
        return BROKEN_WINDOW
    record = json.loads(Path(path).read_text())
    return pd.Timestamp(record["start"]), pd.Timestamp(record["end"])


# --------------------------------------------------------------------------- pipeline


def clean_sales(
    raw: pd.DataFrame,
    search_period: tuple[pd.Timestamp, pd.Timestamp] = WINDOW_SEARCH_PERIOD,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp]]:
    """Run the full cleaning pipeline on the raw table.

    Returns ``(clean, days, window)``: the cleaned rows, the per-day diagnostics
    from ``flag_abnormal_days`` (with ``in_broken_window`` added), and the detected
    broken window. Raw columns are returned unchanged; rows are only deduplicated.
    """
    clean = dedupe_listings(raw)
    days = flag_abnormal_days(daily_counts(clean))
    window = find_broken_window(days.index[days["is_abnormal"]], search_period)
    days["in_broken_window"] = (days.index >= window[0]) & (days.index <= window[1])

    sale_day = clean["date"].dt.normalize()
    abnormal = set(days.index[days["is_abnormal"]])
    clean["brand_clean"] = clean_brand(clean["brand_slug"])
    clean["valid_price"] = clean["price_usd"].gt(0)  # NaN compares False
    clean["in_broken_window"] = sale_day.between(window[0], window[1])
    clean["is_isolated_abnormal_day"] = sale_day.isin(abnormal) & ~clean["in_broken_window"]
    return clean, days, window
