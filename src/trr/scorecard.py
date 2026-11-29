"""Track C: sourcing scorecard (notebook 07, PROPOSAL §4).

Combines two segment-level files, read as inputs (no Track A/B code is imported):

- ``price_momentum_segment.parquet`` (Track B, notebook 05): price momentum per
  ``brand_family`` × ``category_2``, raw and relative to the category.
- ``sell_metrics_segment.parquet`` (Track A, notebook 06), level ``brand_category``:
  median days on market (DOM), markdown shares, YoY supply growth.

Rules
-----
- **Segment:** ``brand_family`` × ``category_2`` with at least 500 sales.
- **x, price:** ``momentum_vs_category``. A segment gets a price signal only when
  ``momentum_available`` is true and ``direction`` is ``outpacing`` or ``lagging``
  (its 95% band excludes 0). Everything else is "No clear price signal".
- **y, speed:** ``median_dom`` minus the median of ``median_dom`` across the scored
  segments in the same ``category_2``. **Fast** means below the category median, **slow**
  above it.
- **Tie-break:** median DOM is a whole number of days, so a segment can sit exactly at
  its category median (flagged ``at_category_median``). Such a segment is fast if its
  ``share_sold_30d`` is above the median ``share_sold_30d`` of the scored segments in
  its category, and slow if below. If that ties too (or is missing), it counts as slow.
  ``speed_by_tiebreak`` marks the segments decided this way.
- **Quadrants:** outpacing + fast = Source aggressively; outpacing + slow = Source
  selectively; lagging + fast = Volume play; lagging + slow = Deprioritize.

Robustness
----------
``momentum_excl_broken_window`` is a raw (not category-relative) change from a segment
refit without the broken-window sales. It is put on the vs-category scale by
subtracting ``category_change_excl_broken_window``: the category's change refitted
without the same sales (notebook 05, ``trr.indices.category_change_excl_broken_window``).
Both sides then drop the same sales and average the same window months. Subtracting the
full-fit category change instead would mix two fits: dropping the window moves the
category too (handbags −6.1% → −4.7%, shoes −8.4% → −7.4%), which would shift every
segment in it. The refit has no bootstrap band, so the robustness check re-classifies
only segments that had a signal, by the sign of the refitted vs-category momentum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEGMENT_KEY = ["brand_family", "category_2"]
MIN_SEGMENT_SALES = 500
SELL_LEVEL = "brand_category"

NO_SIGNAL = "No clear price signal"
QUADRANTS = {
    ("outpacing", "fast"): "Source aggressively",
    ("outpacing", "slow"): "Source selectively",
    ("lagging", "fast"): "Volume play",
    ("lagging", "slow"): "Deprioritize",
}
QUADRANT_ORDER = [*QUADRANTS.values(), NO_SIGNAL]


# ------------------------------------------------------------------------- join


@dataclass
class JoinReport:
    """Result of matching the two segment files on ``SEGMENT_KEY``."""

    n_momentum: int
    n_sell: int
    n_matched: int
    momentum_only: pd.DataFrame
    sell_only: pd.DataFrame

    @property
    def is_one_to_one(self) -> bool:
        return self.momentum_only.empty and self.sell_only.empty

    def summary(self) -> str:
        return (
            f"momentum {self.n_momentum} rows, sell metrics {self.n_sell} rows, "
            f"matched {self.n_matched}; only in momentum: {len(self.momentum_only)}, "
            f"only in sell metrics: {len(self.sell_only)}"
        )


def select_sell_segments(sell: pd.DataFrame, min_sales: int = MIN_SEGMENT_SALES) -> pd.DataFrame:
    """Track A's ``brand_category`` rows with at least ``min_sales`` sales."""
    keep = (sell["level"] == SELL_LEVEL) & (sell["sales"] >= min_sales)
    return (
        sell.loc[keep]
        .drop(columns=["level", "subcategory"], errors="ignore")
        .reset_index(drop=True)
    )


def join_inputs(
    momentum: pd.DataFrame, sell: pd.DataFrame, min_sales: int = MIN_SEGMENT_SALES
) -> tuple[pd.DataFrame, JoinReport]:
    """Inner-join momentum and sell metrics on the segment key, reporting mismatches.

    Raises ``ValueError`` if either side has duplicate keys. Columns present in both files
    (e.g. ``sales_recent``, which the tracks define over different windows) keep the sell
    metrics name and get a ``_momentum`` suffix on the momentum side.
    """
    sell = select_sell_segments(sell, min_sales)
    for name, frame in (("momentum", momentum), ("sell metrics", sell)):
        if frame.duplicated(SEGMENT_KEY).any():
            raise ValueError(f"duplicate segment keys in {name}")
    merged = sell.merge(
        momentum, on=SEGMENT_KEY, how="outer", indicator=True, suffixes=("", "_momentum")
    )
    report = JoinReport(
        n_momentum=len(momentum),
        n_sell=len(sell),
        n_matched=int((merged["_merge"] == "both").sum()),
        momentum_only=merged.loc[merged["_merge"] == "right_only", SEGMENT_KEY].reset_index(
            drop=True
        ),
        sell_only=merged.loc[merged["_merge"] == "left_only", SEGMENT_KEY].reset_index(drop=True),
    )
    joined = merged[merged["_merge"] == "both"].drop(columns="_merge").reset_index(drop=True)
    return joined, report


# --------------------------------------------------------------------- price axis


def category_log_change(momentum: pd.DataFrame, tol: float = 1e-6) -> pd.Series:
    """Each category's own 6-vs-6 log change, recovered from raw and vs-category momentum.

    Raises ``ValueError`` if the implied change is not constant within a category.
    """
    ok = momentum.dropna(subset=["momentum", "momentum_vs_category"])
    implied = np.log1p(ok["momentum"]) - np.log1p(ok["momentum_vs_category"])
    by_cat = implied.groupby(ok["category_2"])
    spread = by_cat.max() - by_cat.min()
    if (spread > tol).any():
        raise ValueError(f"category change not constant: {spread[spread > tol].to_dict()}")
    return by_cat.mean().rename("category_log_change")


def category_log_change_excl_broken_window(momentum: pd.DataFrame, tol: float = 1e-6) -> pd.Series:
    """Each category's log change refitted without broken-window sales, from notebook 05.

    Read from ``category_change_excl_broken_window`` (a percentage change, constant
    within a category). Raises ``KeyError`` if the column is missing (notebook 05 older
    than PR #12) and ``ValueError`` if it is not constant within a category.
    """
    col = "category_change_excl_broken_window"
    if col not in momentum.columns:
        raise KeyError(f"{col} missing from the momentum file; re-run notebook 05")
    ok = momentum.dropna(subset=[col])
    by_cat = np.log1p(ok[col]).groupby(ok["category_2"])
    spread = by_cat.max() - by_cat.min()
    if (spread > tol).any():
        raise ValueError(f"{col} not constant: {spread[spread > tol].to_dict()}")
    return by_cat.mean().rename("category_log_change_excl_broken_window")


def relative_to_category(
    raw_momentum: pd.Series, category: pd.Series, category_change: pd.Series
) -> pd.Series:
    """Raw momentum expressed relative to its category: exp(log1p(raw) − category change) − 1."""
    return np.expm1(np.log1p(raw_momentum) - category.map(category_change).to_numpy())


def price_signal(direction: pd.Series, available: pd.Series) -> pd.Series:
    """``outpacing`` / ``lagging`` where the signal is usable, missing otherwise."""
    usable = available.fillna(False).astype(bool) & direction.isin(["outpacing", "lagging"])
    return direction.where(usable)


# --------------------------------------------------------------------- speed axis


def dom_vs_category(
    median_dom: pd.Series, category: pd.Series, share_sold_30d: pd.Series | None = None
) -> pd.DataFrame:
    """Segment median DOM minus the median of segment medians in its category, and speed.

    Fast = below the category median DOM, slow = above. A segment exactly at the median
    is broken by ``share_sold_30d`` against its category's median share (higher = fast,
    lower = slow); without ``share_sold_30d``, or if that ties too, it counts as slow.
    """
    cat_median = median_dom.groupby(category).transform("median")
    rel = median_dom - cat_median
    tied = rel == 0
    fast = rel < 0
    out = {"dom_category_median": cat_median, "dom_vs_category": rel}
    if share_sold_30d is not None:
        share_median = share_sold_30d.groupby(category).transform("median")
        tie_fast = tied & (share_sold_30d > share_median)
        fast = fast | tie_fast
        out["share_30d_category_median"] = share_median
        out["share_30d_vs_category"] = share_sold_30d - share_median
    out["speed"] = np.where(fast, "fast", np.where(rel.notna(), "slow", None))
    out["at_category_median"] = tied
    out["speed_by_tiebreak"] = tied & (share_sold_30d is not None)
    return pd.DataFrame(out, index=median_dom.index)


# ---------------------------------------------------------------------- quadrants


def assign_quadrant(signal: pd.Series, speed: pd.Series) -> pd.Series:
    """Quadrant label per segment; no price signal (or no speed) → ``NO_SIGNAL``."""
    labels = [QUADRANTS.get((s, v), NO_SIGNAL) for s, v in zip(signal, speed, strict=True)]
    return pd.Series(
        pd.Categorical(labels, categories=QUADRANT_ORDER), index=signal.index, name="quadrant"
    )


def build_scorecard(joined: pd.DataFrame) -> pd.DataFrame:
    """Add speed, price signal, quadrant and the broken-window robustness columns."""
    out = joined.copy()
    out = out.join(dom_vs_category(out["median_dom"], out["category_2"], out["share_sold_30d"]))
    out["price_signal"] = price_signal(out["direction"], out["momentum_available"])
    out["quadrant"] = assign_quadrant(out["price_signal"], out["speed"])

    # Refit minus the category refitted without the same sales (not the full-fit change).
    excl_cat_change = category_log_change_excl_broken_window(out)
    out["momentum_excl_vs_category"] = relative_to_category(
        out["momentum_excl_broken_window"], out["category_2"], excl_cat_change
    )
    excl_sign = np.sign(out["momentum_excl_vs_category"])
    excl_signal = pd.Series(
        np.select([excl_sign > 0, excl_sign < 0], ["outpacing", "lagging"], default=None),
        index=out.index,
    ).where(out["price_signal"].notna())
    out["quadrant_excl_broken_window"] = assign_quadrant(excl_signal, out["speed"])
    return out


def robustness_summary(scorecard: pd.DataFrame) -> dict:
    """Share of classified segments that keep their quadrant without the broken window."""
    classified = scorecard[scorecard["quadrant"] != NO_SIGNAL]
    kept = classified["quadrant"] == classified["quadrant_excl_broken_window"]
    sales = classified["sales"]
    return {
        "classified": len(classified),
        "kept": int(kept.sum()),
        "kept_share": float(kept.mean()) if len(classified) else np.nan,
        "kept_share_of_sales": float(sales[kept].sum() / sales.sum())
        if len(classified)
        else np.nan,
        "moved": classified.loc[
            ~kept, [*SEGMENT_KEY, "sales", "quadrant", "quadrant_excl_broken_window"]
        ],
    }


# ---------------------------------------------------------------------------- GMV


def segment_gmv(sales: pd.DataFrame) -> pd.DataFrame:
    """Sales count and GMV (sum of sold price, USD) per segment from listing-level rows."""
    return (
        sales.groupby(SEGMENT_KEY, observed=True)
        .agg(gmv_sales=("price_usd", "size"), gmv=("price_usd", "sum"))
        .reset_index()
    )


def top_by_quadrant(scorecard: pd.DataFrame, n: int = 5, by: str = "sales") -> pd.DataFrame:
    """The ``n`` largest segments in each quadrant, quadrants in ``QUADRANT_ORDER``."""
    return (
        scorecard.sort_values(by, ascending=False)
        .groupby("quadrant", observed=True, sort=False)
        .head(n)
        .sort_values(["quadrant", by], ascending=[True, False])
        .reset_index(drop=True)
    )
