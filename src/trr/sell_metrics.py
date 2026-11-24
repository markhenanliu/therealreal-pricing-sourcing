"""Track A: sell speed and markdowns (notebook 06).

Moves the exploratory logic from notebook 01 (Track C) into shared functions, with the
same rules, so notebooks 01, 06 and the scorecard (07) report the same numbers.

Listing date and days on market
-------------------------------
``listing_id`` is assigned in time order. For each crawl date take the highest ID sold
so far (running maximum). An item's **estimated listing date** is the first date that
running maximum reaches its ID. IDs at or below the first day's maximum were listed
before the data starts and stay undated. **DOM (days on market)** = sale date −
estimated listing date, in days. Because the running maximum includes the item's own
sale, DOM is never negative.

DOM cohort
----------
Segments are compared on items **listed 1 Aug 2025 – 31 May 2026** and **not sold in
the broken window** (``in_dom_cohort``). Earlier IDs can't all be dated, items listed
later haven't had time to sell slowly, and broken-window sales are dated up to weeks
late (``date`` is the crawl date, see ``docs/DATA_QUALITY.md``).

Markdowns
---------
A price ending in .25, .50 or .75 is the footprint of a percentage discount on a round
list price ($232.50 = 75% of $310). The flag catches only discounts that leave such
cents, so markdown shares are a **lower bound**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COHORT_START = pd.Timestamp("2025-08-01")
COHORT_END = pd.Timestamp("2026-05-31")
FAST_SALE_DAYS = 30
MARKDOWN_CENTS = (25, 50, 75)

# Same calendar window in both years for YoY supply growth (data ends 17 Oct 2026).
YOY_WINDOW = ("08-01", "10-17")
YOY_YEARS = (2025, 2026)

# Last 6 months of data, for a recent markdown share.
RECENT_START = pd.Timestamp("2026-04-18")

SEGMENT_LEVELS = {
    "brand_category": ["brand_family", "category_2"],
    "brand_subcategory": ["brand_family", "category_2", "subcategory"],
}


def estimate_list_date(df: pd.DataFrame) -> pd.Series:
    """Estimated listing date per row (NaT for IDs listed before the data starts)."""
    lid = df["listing_id"].astype("int64").to_numpy()
    running_max = df.assign(_lid=lid).groupby("date")["_lid"].max().cummax()
    pos = np.searchsorted(running_max.to_numpy(), lid, side="left")
    dated = (pos > 0) & (pos < len(running_max))
    dates = running_max.index[np.clip(pos, 0, len(running_max) - 1)]
    return pd.Series(dates, index=df.index).where(dated)


def markdown_flag(price: pd.Series) -> pd.Series:
    """True when the price ends in .25, .50 or .75."""
    cents = (price.astype(float) * 100).round() % 100
    return cents.isin(MARKDOWN_CENTS)


def add_sell_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with listing-level sell columns added.

    Needs ``listing_id``, ``date``, ``price_usd`` and ``in_broken_window`` (clean table).
    Adds ``est_list_date``, ``dom``, ``in_dom_cohort``, ``sold_within_30d`` (only
    meaningful inside the cohort) and ``markdown_flag``.
    """
    missing = {"listing_id", "date", "price_usd", "in_broken_window"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["est_list_date"] = estimate_list_date(out)
    out["dom"] = (out["date"] - out["est_list_date"]).dt.days.astype("Int32")
    out["in_dom_cohort"] = out["est_list_date"].between(COHORT_START, COHORT_END) & ~out[
        "in_broken_window"
    ].astype(bool)
    out["sold_within_30d"] = out["in_dom_cohort"] & out["dom"].le(FAST_SALE_DAYS).fillna(False)
    out["markdown_flag"] = markdown_flag(out["price_usd"])
    return out


def segment_sell_metrics(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sell metrics per segment.

    ``df`` needs the columns from ``add_sell_metrics`` plus ``is_isolated_abnormal_day``
    and the ``by`` columns. Returns one row per segment with:

    - ``sales``: all clean sales; ``sales_recent``: sales since 18 Apr 2026.
    - ``dom_sales``, ``median_dom``, ``share_sold_30d``: on the DOM cohort.
    - ``median_dom_normal_days``: same, also dropping isolated abnormal crawl days
      (sensitivity check; backfill days make old items look slower).
    - ``markdown_share`` (all sales) and ``markdown_share_recent``.
    - ``sales_aug_oct_2025``, ``sales_aug_oct_2026``, ``yoy_growth``: supply growth,
      1 Aug – 17 Oct each year.
    """
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    month_day = d["date"].dt.strftime("%m-%d")
    in_yoy = month_day.between(*YOY_WINDOW)
    recent = d["date"].ge(RECENT_START)
    cohort = d["in_dom_cohort"]
    normal = cohort & ~d["is_isolated_abnormal_day"].astype(bool)
    dom = d["dom"].astype("float64")

    g = d.groupby(by, observed=True, dropna=False)
    out = pd.DataFrame(
        {
            "sales": g.size(),
            "sales_recent": recent.groupby([d[c] for c in by], dropna=False).sum(),
            "dom_sales": cohort.groupby([d[c] for c in by], dropna=False).sum(),
            "median_dom": dom.where(cohort).groupby([d[c] for c in by], dropna=False).median(),
            "share_sold_30d": d["sold_within_30d"]
            .where(cohort)
            .astype("float64")
            .groupby([d[c] for c in by], dropna=False)
            .mean(),
            "median_dom_normal_days": dom.where(normal)
            .groupby([d[c] for c in by], dropna=False)
            .median(),
            "markdown_share": d["markdown_flag"]
            .astype("float64")
            .groupby([d[c] for c in by], dropna=False)
            .mean(),
            "markdown_share_recent": d["markdown_flag"]
            .astype("float64")
            .where(recent)
            .groupby([d[c] for c in by], dropna=False)
            .mean(),
        }
    )
    for year in YOY_YEARS:
        mask = in_yoy & d["date"].dt.year.eq(year)
        out[f"sales_aug_oct_{year}"] = mask.groupby([d[c] for c in by], dropna=False).sum()
    first, last = (out[f"sales_aug_oct_{y}"] for y in YOY_YEARS)
    out["yoy_growth"] = (last / first.where(first > 0)) - 1
    return out.reset_index()


def build_segment_table(df: pd.DataFrame) -> pd.DataFrame:
    """Both segment levels stacked, with a ``level`` column.

    ``brand_category`` rows have ``subcategory`` = NaN. Sorted by level, then sales.
    """
    frames = []
    for level, by in SEGMENT_LEVELS.items():
        t = segment_sell_metrics(df, by).assign(level=level)
        frames.append(t)
    table = pd.concat(frames, ignore_index=True)
    cols = ["level", "brand_family", "category_2", "subcategory"]
    rest = [c for c in table.columns if c not in cols]
    return (
        table[cols + rest]
        .sort_values(["level", "sales"], ascending=[True, False])
        .reset_index(drop=True)
    )
