"""Cleaning rules for the raw sales table (used by notebooks/02_data_quality.ipynb).

The cleaned table keeps all 11 raw columns with their original names and dtypes and
only adds columns, so code written against the raw schema (e.g. Track B's
``trr.pricing.load_pricing_sample``) reads ``data/interim/sales_clean.parquet``
unchanged.

Steps, in the order ``clean_sales`` applies them:

1. ``drop_invalid_rows``: drop rows with a missing or zero price, or a missing title.
2. ``dedupe_listings``: keep the first (earliest-dated) occurrence of each listing_id.
   Dropping invalid rows first means a listing whose first record has no price keeps
   its later valid record (same order as Track B's loader).
3. ``detect_broken_window``: find the Feb-Apr 2026 crawl outage on the deduplicated
   daily counts (rule below), plus the isolated abnormal days outside it.
4. ``add_brand_clean``: ``brand_clean`` from ``brand_slug`` (Track B's rule).
5. ``add_window_flags``: ``in_broken_window`` and ``is_isolated_abnormal_day``.

Broken-window rule (docs/PROPOSAL.md v2, section 2): a day is abnormal if it has no
rows, or if its deduplicated row count is below 50% or above 200% of the median of
the surrounding 28 days (14 before, 14 after; the day itself and missing days are
left out). Within Feb-Apr 2026 the window runs from the first to the last abnormal
day, merging abnormal days fewer than 7 days apart; a cluster that crosses the edge
of Feb-Apr is kept whole. Abnormal days outside the window are "isolated".

The detected window is written to ``data/interim/broken_window.json``.
``trr.config.BROKEN_WINDOW`` holds the same dates, and ``load_broken_window`` falls back
to it when the JSON is absent.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from trr.config import BROKEN_WINDOW, GENERIC_BRAND_SLUGS, INTERIM_DIR

BROKEN_WINDOW_FILE = INTERIM_DIR / "broken_window.json"

# Period in which the broken window is searched for (PROPOSAL section 2).
WINDOW_SEARCH_PERIOD = (pd.Timestamp("2026-02-01"), pd.Timestamp("2026-04-30"))

# Parameters of the abnormal-day rule.
SURROUNDING_DAYS = 28  # 14 before + 14 after
LOW_RATIO = 0.5
HIGH_RATIO = 2.0
MAX_GAP_DAYS = 7

FLAG_COLUMNS = ["brand_clean", "in_broken_window", "is_isolated_abnormal_day"]


# --------------------------------------------------------------------------- rows


def dedupe_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first occurrence of each ``listing_id``: its earliest sale date.

    Ties on the same date keep the row that comes first in the input. This is the
    same rule as Track B's ``prepare_pricing_data``. The result is sorted by date,
    then numeric listing ID.
    """
    out = df.sort_values(["listing_id", "date"], kind="stable").drop_duplicates("listing_id")
    order = pd.to_numeric(out["listing_id"], errors="coerce")
    out = out.assign(_order=order).sort_values(["date", "_order"], kind="stable")
    return out.drop(columns="_order").reset_index(drop=True)


def invalid_row_reasons(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean masks for each reason a row is dropped (a row can have several)."""
    return pd.DataFrame(
        {
            "price_missing": df["price_usd"].isna(),
            "price_zero": df["price_usd"].eq(0),
            "title_missing": df["title"].isna(),
        },
        index=df.index,
    )


def drop_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose price is missing or 0, or whose title is missing."""
    keep = ~invalid_row_reasons(df).any(axis=1)
    return df.loc[keep].reset_index(drop=True)


def clean_brand(brand_slug: pd.Series) -> pd.Series:
    """Track B's brand rule: missing/blank -> "unknown"; generic words -> "unbranded"."""
    brand = brand_slug.fillna("unknown").astype(str).str.strip().str.lower()
    brand = brand.mask(brand.eq(""), "unknown")
    return brand.mask(brand.isin(GENERIC_BRAND_SLUGS), "unbranded")


def add_brand_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``brand_clean`` added; ``brand_slug`` is left unchanged."""
    return df.assign(brand_clean=clean_brand(df["brand_slug"]))


# --------------------------------------------------------------------------- days


def daily_counts(df: pd.DataFrame) -> pd.Series:
    """Rows per calendar day, with days that have no rows filled as 0."""
    counts = df.groupby(df["date"].dt.normalize()).size()
    full = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    return counts.reindex(full, fill_value=0).rename("n_rows").rename_axis("date")


def surrounding_median(counts: pd.Series, surrounding_days: int = SURROUNDING_DAYS) -> pd.Series:
    """Median of the ``surrounding_days`` around each day, excluding the day itself.

    Missing days (count 0) are left out so an outage does not drag the reference
    down. At the edges of the data at least half the surrounding days must be observed.
    """
    half = surrounding_days // 2
    values = counts.where(counts > 0).to_numpy(dtype=float)
    windows = sliding_window_view(np.pad(values, half, constant_values=np.nan), 2 * half + 1)
    windows = windows.copy()
    windows[:, half] = np.nan  # leave out the day itself
    n_observed = (~np.isnan(windows)).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows -> NaN
        median = np.nanmedian(windows, axis=1)
    median[n_observed < half] = np.nan
    return pd.Series(median, index=counts.index, name="surrounding_median")


def flag_abnormal_days(
    counts: pd.Series,
    surrounding_days: int = SURROUNDING_DAYS,
    low: float = LOW_RATIO,
    high: float = HIGH_RATIO,
) -> pd.DataFrame:
    """Per-day table: count, surrounding median, ratio, is_missing, is_abnormal."""
    median = surrounding_median(counts, surrounding_days)
    ratio = counts / median
    out = pd.DataFrame({"n_rows": counts, "surrounding_median": median, "ratio": ratio})
    out["is_missing"] = counts.eq(0)
    out["is_abnormal"] = out["is_missing"] | ratio.lt(low) | ratio.gt(high)
    return out


def window_span(
    abnormal_days: pd.DatetimeIndex,
    search_period: tuple[pd.Timestamp, pd.Timestamp] = WINDOW_SEARCH_PERIOD,
    max_gap_days: int = MAX_GAP_DAYS,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last day (inclusive) of the abnormal-day clusters touching the period.

    Abnormal days fewer than ``max_gap_days`` apart belong to the same cluster.
    """
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(abnormal_days).normalize().unique()))
    if days.empty:
        raise ValueError("No abnormal days given")
    gaps = days.to_series().diff().dt.days.fillna(max_gap_days)
    cluster = gaps.ge(max_gap_days).cumsum().to_numpy()
    start, end = (pd.Timestamp(d) for d in search_period)
    hit = np.unique(cluster[(days >= start) & (days <= end)])
    if hit.size == 0:
        raise ValueError(f"No abnormal days between {start.date()} and {end.date()}")
    members = days[np.isin(cluster, hit)]
    return members.min(), members.max()


@dataclass(frozen=True)
class BrokenWindow:
    """Result of ``detect_broken_window``."""

    start: pd.Timestamp
    end: pd.Timestamp
    isolated_days: list[pd.Timestamp]
    daily: pd.DataFrame = field(repr=False)  # per-day diagnostics

    def contains(self, dates: pd.Series) -> pd.Series:
        return dates.dt.normalize().between(self.start, self.end)


def detect_broken_window(
    df: pd.DataFrame,
    search_period: tuple[pd.Timestamp, pd.Timestamp] = WINDOW_SEARCH_PERIOD,
) -> BrokenWindow:
    """Apply the broken-window rule to a deduplicated sales table."""
    daily = flag_abnormal_days(daily_counts(df))
    start, end = window_span(daily.index[daily["is_abnormal"]], search_period)
    daily["in_broken_window"] = (daily.index >= start) & (daily.index <= end)
    isolated = daily.index[daily["is_abnormal"] & ~daily["in_broken_window"]]
    return BrokenWindow(start, end, list(isolated), daily)


def add_window_flags(df: pd.DataFrame, window: BrokenWindow) -> pd.DataFrame:
    """Return a copy with ``in_broken_window`` and ``is_isolated_abnormal_day`` added."""
    day = df["date"].dt.normalize()
    return df.assign(
        in_broken_window=day.between(window.start, window.end),
        is_isolated_abnormal_day=day.isin(window.isolated_days),
    )


# --------------------------------------------------------------------------- JSON


def save_broken_window(window: BrokenWindow, path: Path = BROKEN_WINDOW_FILE) -> None:
    """Write the window, the isolated abnormal days and the rule parameters to JSON."""
    record = {
        "start": str(window.start.date()),
        "end": str(window.end.date()),
        "isolated_abnormal_days": [str(d.date()) for d in window.isolated_days],
        "rule": {
            "surrounding_days": SURROUNDING_DAYS,
            "low_ratio": LOW_RATIO,
            "high_ratio": HIGH_RATIO,
            "max_gap_days": MAX_GAP_DAYS,
            "search_period": [str(d.date()) for d in WINDOW_SEARCH_PERIOD],
        },
        "generated_by": "notebooks/02_data_quality.ipynb",
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(record, indent=2) + "\n")


def load_broken_window(path: Path = BROKEN_WINDOW_FILE) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(start, end) of the broken window, both inclusive, as written by notebook 02.

    Falls back to the provisional ``trr.config.BROKEN_WINDOW`` (with a warning) if the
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
) -> tuple[pd.DataFrame, BrokenWindow, pd.DataFrame]:
    """Run all steps. Returns ``(clean, window, steps)``.

    ``steps`` lists the rows dropped or flagged at each step, for the summary table.
    """
    reasons = invalid_row_reasons(raw)
    valid = drop_invalid_rows(raw)
    deduped = dedupe_listings(valid)
    window = detect_broken_window(deduped, search_period)
    clean = add_window_flags(add_brand_clean(deduped), window)

    steps = pd.DataFrame(
        [
            ("Raw rows", "", len(raw)),
            ("Price missing", "dropped", int(reasons["price_missing"].sum())),
            ("Price = 0", "dropped", int(reasons["price_zero"].sum())),
            ("Title missing", "dropped", int(reasons["title_missing"].sum())),
            ("Any invalid price or title (union)", "dropped", len(raw) - len(valid)),
            ("Duplicate listing_id (later occurrences)", "dropped", len(valid) - len(deduped)),
            ("Clean rows", "", len(clean)),
            ("brand_clean = 'unknown'", "flagged", int(clean["brand_clean"].eq("unknown").sum())),
            (
                "brand_clean = 'unbranded'",
                "flagged",
                int(clean["brand_clean"].eq("unbranded").sum()),
            ),
            ("in_broken_window", "flagged", int(clean["in_broken_window"].sum())),
            ("is_isolated_abnormal_day", "flagged", int(clean["is_isolated_abnormal_day"].sum())),
        ],
        columns=["step", "action", "rows"],
    )
    return clean, window, steps
