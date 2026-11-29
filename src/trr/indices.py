"""Track B, index fit: brand family × category price indices and momentum (notebook 05).

For each segment (``brand_family`` × ``category_2`` with at least 500 sales) we fit

    log price = a + month effects + subcategory + title attributes (``tf_``)

by ordinary least squares on all of the segment's sales (no penalty, so the month
effects are OLS estimates). The index for month m is ``100 · exp(β_m − β_base)``:
the price of a like-for-like item in month m relative to the base month, holding
the *observed* attributes fixed. Condition, exact quality, promotions and crawl
timing are not observed and can still move it.

Uncertainty: listings are resampled within the segment (``N_BOOT`` refits, weighted
normal equations with multinomial weights). The July 2025 rebase and the momentum are
computed inside every refit, so their 95% bands come from the same replicates.

Momentum (scorecard x-axis): change in the mean log month effect between the six
complete months Apr–Sep 2026 and the six before (Oct 2025 – Mar 2026). Because those
windows are different seasons, ``momentum_vs_category`` also subtracts the same change
for the whole category (all brands, from one category-wide fit), so a segment reads
as outpacing or lagging its category.

All results describe Grips Intelligence's estimates of *sold* listings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.linalg as sla
from sklearn.linear_model import LinearRegression

from trr.config import BROKEN_WINDOW
from trr.pricing import OTHER_BRAND, _indicator, _numeric_block

BASE_MONTH = "2025-03"
SENSITIVITY_BASE_MONTH = "2025-07"
PARTIAL_MONTHS = ("2025-02", "2026-10")
# Months that overlap the broken crawl window (18 Feb – 3 Apr 2026): Feb, Mar, Apr 2026.
BROKEN_WINDOW_MONTHS = tuple(
    str(p) for p in pd.period_range(BROKEN_WINDOW[0], BROKEN_WINDOW[1], freq="M")
)
PRIOR_WINDOW = ("2025-10", "2025-11", "2025-12", "2026-01", "2026-02", "2026-03")
RECENT_WINDOW = ("2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09")

MIN_SEGMENT_SALES = 500  # scorecard segments (PROPOSAL §4)
MIN_MONTH_SALES = 10  # a month is estimated only with at least this many sales
THIN_MONTH_SALES = 30  # below this a month is flagged "thin"
MIN_LEVEL_ROWS = 30  # a subcategory or tf_ column enters a segment fit only if this common
MIN_WINDOW_SALES = 100  # momentum needs this many sales in each window
N_BOOT = 200
SEED = 20261126


def month_range(start: str, end: str) -> list[str]:
    """``YYYY-MM`` strings from ``start`` to ``end`` inclusive."""
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def eligible_segments(df: pd.DataFrame, min_sales: int = MIN_SEGMENT_SALES) -> pd.DataFrame:
    """``brand_family`` × ``category_2`` segments with at least ``min_sales`` sales."""
    counts = (
        df.groupby(["brand_family", "category_2"], observed=True)
        .size()
        .rename("sales")
        .reset_index()
    )
    counts = counts[counts["sales"] >= min_sales]
    for col in ("brand_family", "category_2"):
        counts[col] = counts[col].astype(str)
    return counts.sort_values("sales", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ segment design


@dataclass
class SegmentDesign:
    """Dense design matrix for one segment, with the month columns first."""

    X: np.ndarray
    y: np.ndarray
    months: list[str]  # estimated months, reference month included
    ref_month: str  # month whose effect is fixed at 0
    month_cols: np.ndarray  # column index of each month in ``months`` (-1 for ref)
    names: list[str]
    n_dropped_collinear: int


def _independent_columns(X: np.ndarray, protect: int, tol: float = 1e-7) -> np.ndarray:
    """Boolean mask of columns not in the span of earlier columns.

    Uses the diagonal of R from an unpivoted QR: a (near) zero R_jj means column j
    is a combination of columns 0..j-1. The first ``protect`` columns (intercept and
    months) must survive; anything collinear with them is dropped instead.
    """
    r = np.abs(np.diag(np.linalg.qr(X, mode="r")))
    keep = r > tol * r.max()
    if not keep[:protect].all():
        raise ValueError("Month columns are collinear; check the segment's months")
    return keep


def segment_design(
    seg: pd.DataFrame,
    feature_cols: list[str],
    base_month: str = BASE_MONTH,
    min_month_sales: int = MIN_MONTH_SALES,
    min_level_rows: int = MIN_LEVEL_ROWS,
) -> SegmentDesign:
    """Design for ``log price ~ month + subcategory + tf_`` within one segment.

    Months with fewer than ``min_month_sales`` sales are not estimated (their rows are
    left out). The base month is the reference when it is estimated; otherwise the
    busiest month is, and the base-month index is unavailable.
    """
    counts = seg["month"].value_counts()
    months = sorted(counts.index[counts >= min_month_sales])
    if len(months) < 2:
        raise ValueError("Fewer than two estimable months")
    d = seg.loc[seg["month"].isin(months)]
    ref = base_month if base_month in months else str(counts[months].idxmax())
    other = [m for m in months if m != ref]

    cols = [np.ones(len(d))]
    names = ["intercept"]
    month_values = d["month"].to_numpy()
    for m in other:
        cols.append((month_values == m).astype(float))
        names.append(f"month_{m}")

    sub = d["subcat_key"].astype(str)
    sub_counts = sub.value_counts()
    frequent = sub_counts[sub_counts >= min_level_rows]
    for level in frequent.index[1:]:  # most common subcategory is the reference
        cols.append((sub == level).to_numpy(dtype=float))
        names.append(f"sub_{level}")

    for col in feature_cols:
        v = d[col].to_numpy(dtype=float)
        if np.count_nonzero(v) >= min_level_rows and np.ptp(v) > 0:
            cols.append(v)
            names.append(col)

    X = np.column_stack(cols)
    keep = _independent_columns(X, protect=1 + len(other))
    X = X[:, keep]
    names = [n for n, k in zip(names, keep, strict=True) if k]
    month_cols = np.array([-1 if m == ref else names.index(f"month_{m}") for m in months])
    return SegmentDesign(
        X=X,
        y=d["log_price"].to_numpy(dtype=float),
        months=months,
        ref_month=ref,
        month_cols=month_cols,
        names=names,
        n_dropped_collinear=int((~keep).sum()),
    )


def _solve(XtX: np.ndarray, Xty: np.ndarray) -> np.ndarray:
    """OLS normal equations; columns with no weight get NaN."""
    beta = np.full(len(Xty), np.nan)
    active = np.diag(XtX) > 0
    A, b = XtX[np.ix_(active, active)], Xty[active]
    try:
        beta[active] = sla.cho_solve(sla.cho_factor(A, check_finite=False), b, check_finite=False)
    except np.linalg.LinAlgError:
        beta[active] = np.linalg.lstsq(A, b, rcond=None)[0]
    return beta


def _month_effects(design: SegmentDesign, beta: np.ndarray) -> np.ndarray:
    """Month effects in ``design.months`` order, reference month = 0."""
    out = np.zeros(len(design.months))
    has = design.month_cols >= 0
    out[has] = beta[design.month_cols[has]]
    return out


def fit_month_effects(
    design: SegmentDesign, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Point month effects and an ``(n_boot, n_months)`` array of bootstrap effects.

    Each replicate draws multinomial weights (resampling listings with replacement)
    and solves the weighted normal equations. A month whose rows all get weight 0
    in a replicate is NaN in that replicate.
    """
    X, y = design.X, design.y
    point = _month_effects(design, _solve(X.T @ X, X.T @ y))
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = np.empty((n_boot, len(design.months)))
    for b in range(n_boot):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)
        Xw = X * w[:, None]
        boot[b] = _month_effects(design, _solve(X.T @ Xw, Xw.T @ y))
    return point, boot


def hc1_month_se(design: SegmentDesign) -> pd.Series:
    """Heteroskedasticity-robust (HC1) standard errors of the month effects.

    A cross-check on the bootstrap: each effect is relative to the reference month.
    """
    X, y = design.X, design.y
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    n, p = X.shape
    meat = X.T @ (X * (e**2)[:, None])
    cov = XtX_inv @ meat @ XtX_inv * n / (n - p)
    se = np.zeros(len(design.months))
    has = design.month_cols >= 0
    se[has] = np.sqrt(np.diag(cov)[design.month_cols[has]])
    return pd.Series(se, index=design.months, name="hc1_se")


# ------------------------------------------------------------------- category fit


def category_month_effects(
    cat: pd.DataFrame,
    feature_cols: list[str],
    min_brand_sales: int = 100,
    min_month_sales: int = MIN_MONTH_SALES,
    min_level_rows: int = MIN_LEVEL_ROWS,
) -> pd.Series:
    """Like-for-like month effects for a whole category (all brands), point estimate.

    ``log price ~ month + brand_family + subcategory + tf_``, sparse OLS. Brand families
    with fewer than ``min_brand_sales`` sales share one level. Used only to remove the
    shared (largely seasonal) shift from segment momentum.
    """
    counts = cat["month"].value_counts()
    months = sorted(counts.index[counts >= min_month_sales])
    d = cat.loc[cat["month"].isin(months)]
    ref = str(counts[months].idxmax())
    month_vocab = pd.Index([m for m in months if m != ref])

    brand = d["brand_family"].astype(str)
    bcounts = brand.value_counts()
    brand_vocab = pd.Index(sorted(bcounts.index[bcounts >= min_brand_sales]))
    brand = brand.where(brand.isin(brand_vocab), OTHER_BRAND)
    scounts = d["subcat_key"].astype(str).value_counts()
    sub_vocab = pd.Index(scounts.index[scounts >= min_level_rows][1:])
    tf = [c for c in feature_cols if np.count_nonzero(d[c].to_numpy()) >= min_level_rows]

    import scipy.sparse as sp

    X = sp.hstack(
        [
            _indicator(d["month"], month_vocab),
            _indicator(brand, brand_vocab),
            _indicator(d["subcat_key"], sub_vocab),
            _numeric_block(d, tf),
        ],
        format="csr",
    )
    model = LinearRegression().fit(X, d["log_price"].to_numpy())
    effects = pd.Series(0.0, index=months)
    effects[month_vocab] = model.coef_[: len(month_vocab)]
    return effects


def category_change_excl_broken_window(
    cat: pd.DataFrame, feature_cols: list[str], **kwargs
) -> float:
    """Category window change (log) refitted without broken-window sales.

    The baseline for reading ``momentum_excl_broken_window`` against its category: both
    drop the same sales and average the window months they have left (March 2026 has
    none). Subtracting the full-fit category change instead mixes two fits. ``kwargs``
    go to :func:`category_month_effects`.
    """
    kept = cat.loc[~cat["in_broken_window"].to_numpy()]
    effects = category_month_effects(kept, feature_cols, **kwargs)
    return float(window_change(effects.to_numpy(), list(effects.index), require_all=False))


# ----------------------------------------------------------------- index + momentum


def window_change(
    effects: pd.Series | np.ndarray, months: list[str], require_all: bool = True
) -> float | np.ndarray:
    """Mean log effect over ``RECENT_WINDOW`` minus mean over ``PRIOR_WINDOW``.

    Works on one vector of month effects or on a 2-D array (rows = replicates).
    Independent of the base month. With ``require_all`` (the default) any missing
    window month gives NaN; otherwise each window averages the months it has
    (used for the broken-window sensitivity, where March 2026 has no sales left).
    """
    arr = np.asarray(effects, dtype=float)
    pos = {m: i for i, m in enumerate(months)}
    prior_m = [m for m in PRIOR_WINDOW if m in pos]
    recent_m = [m for m in RECENT_WINDOW if m in pos]
    complete = len(prior_m) == len(PRIOR_WINDOW) and len(recent_m) == len(RECENT_WINDOW)
    if (require_all and not complete) or not prior_m or not recent_m:
        return np.nan if arr.ndim == 1 else np.full(arr.shape[0], np.nan)
    prior = arr[..., [pos[m] for m in prior_m]]
    recent = arr[..., [pos[m] for m in recent_m]]
    return recent.mean(axis=-1) - prior.mean(axis=-1)


def _band(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def _rebased(point: np.ndarray, boot: np.ndarray, months: list[str], base: str):
    """Index (100 · exp) relative to ``base`` with bootstrap band, per month."""
    if base not in months:
        nan = np.full(len(months), np.nan)
        return nan, nan, nan
    j = months.index(base)
    idx = 100 * np.exp(point - point[j])
    boot_idx = 100 * np.exp(boot - boot[:, [j]])
    lo = np.array([_band(boot_idx[:, k])[0] for k in range(len(months))])
    hi = np.array([_band(boot_idx[:, k])[1] for k in range(len(months))])
    return idx, lo, hi


def segment_index_table(
    seg: pd.DataFrame,
    design: SegmentDesign,
    point: np.ndarray,
    boot: np.ndarray,
    all_months: list[str],
) -> pd.DataFrame:
    """One row per month of ``all_months`` (the output contract of notebook 05)."""
    idx, lo, hi = _rebased(point, boot, design.months, BASE_MONTH)
    jidx, jlo, jhi = _rebased(point, boot, design.months, SENSITIVITY_BASE_MONTH)
    est = pd.DataFrame(
        {
            "index": idx,
            "lower": lo,
            "upper": hi,
            "index_jul2025": jidx,
            "lower_jul2025": jlo,
            "upper_jul2025": jhi,
        },
        index=design.months,
    )
    stats = seg.groupby("month")["price_usd"].agg(sales="size", median="median")
    out = pd.DataFrame(index=pd.Index(all_months, name="month")).join(est).join(stats)
    out["sales"] = out["sales"].fillna(0).astype(int)
    base_median = stats["median"].get(BASE_MONTH, np.nan)
    out["naive_median_index"] = 100 * out.pop("median") / base_median
    # First match wins: a broken-window month is flagged as such even when it is also thin.
    out["quality_flag"] = np.select(
        [
            out["index"].isna(),
            out.index.isin(PARTIAL_MONTHS),
            out.index.isin(BROKEN_WINDOW_MONTHS),
            out["sales"] < THIN_MONTH_SALES,
        ],
        ["unavailable", "partial", "broken_window", "thin"],
        default="ok",
    )
    return out.reset_index()


def segment_momentum(
    seg: pd.DataFrame,
    design: SegmentDesign,
    point: np.ndarray,
    boot: np.ndarray,
    category_change: float,
    excl_window_change: float = np.nan,
) -> dict[str, object]:
    """Momentum columns of the output contract for one segment."""
    sales = seg["month"].value_counts()
    prior_n = int(sales.reindex(PRIOR_WINDOW, fill_value=0).sum())
    recent_n = int(sales.reindex(RECENT_WINDOW, fill_value=0).sum())
    window_months_ok = all(sales.get(m, 0) >= MIN_MONTH_SALES for m in PRIOR_WINDOW + RECENT_WINDOW)
    available = window_months_ok and min(prior_n, recent_n) >= MIN_WINDOW_SALES

    change = window_change(point, design.months)
    boot_change = window_change(boot, design.months)
    lo, hi = _band(boot_change)
    rel = change - category_change
    rlo, rhi = lo - category_change, hi - category_change

    med = seg.groupby("month")["price_usd"].median()
    naive = np.nan
    if all(m in med.index for m in PRIOR_WINDOW + RECENT_WINDOW):
        naive = np.log(med[list(RECENT_WINDOW)]).mean() - np.log(med[list(PRIOR_WINDOW)]).mean()

    def pct(x: float) -> float:
        return float(np.exp(x) - 1) if np.isfinite(x) else np.nan

    direction = None
    if available and np.isfinite(rlo):
        direction = "outpacing" if rlo > 0 else "lagging" if rhi < 0 else "in_line"
    return {
        "prior_window": f"{PRIOR_WINDOW[0]}..{PRIOR_WINDOW[-1]}",
        "recent_window": f"{RECENT_WINDOW[0]}..{RECENT_WINDOW[-1]}",
        "sales_prior": prior_n,
        "sales_recent": recent_n,
        "momentum": pct(change),
        "momentum_lower": pct(lo),
        "momentum_upper": pct(hi),
        "momentum_vs_category": pct(rel),
        "vs_category_lower": pct(rlo),
        "vs_category_upper": pct(rhi),
        "naive_momentum": pct(naive),
        "momentum_excl_broken_window": pct(excl_window_change),
        "direction": direction,
        "momentum_available": bool(available),
    }


def run_segments(
    data: pd.DataFrame,
    segments: pd.DataFrame,
    feature_cols: list[str],
    category_changes: dict[str, float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
    progress_every: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Index table, momentum table and per-segment diagnostics for ``segments``.

    ``data`` needs ``brand_family``, ``category_2``, ``month``, ``subcat_key``,
    ``log_price``, ``price_usd``, ``in_broken_window`` and ``feature_cols``.
    """
    all_months = sorted(data["month"].unique())
    key = data["brand_family"].astype(str) + "|" + data["category_2"].astype(str)
    groups = key.groupby(key).indices
    index_rows, momentum_rows, diag_rows = [], [], []
    for i, row in enumerate(segments.itertuples(index=False)):
        seg = data.iloc[groups[f"{row.brand_family}|{row.category_2}"]]
        keys = {"brand_family": row.brand_family, "category_2": row.category_2}
        try:
            design = segment_design(seg, feature_cols)
        except ValueError as err:
            diag_rows.append({**keys, "status": f"not estimated: {err}"})
            continue
        point, boot = fit_month_effects(design, n_boot=n_boot, seed=seed + i)

        excl = seg.loc[~seg["in_broken_window"].to_numpy()]
        try:
            d_ex = segment_design(excl, feature_cols)
            p_ex = _month_effects(d_ex, _solve(d_ex.X.T @ d_ex.X, d_ex.X.T @ d_ex.y))
            # The broken window covers all of March 2026, so average the months left.
            excl_change = window_change(p_ex, d_ex.months, require_all=False)
        except ValueError:
            excl_change = np.nan

        table = segment_index_table(seg, design, point, boot, all_months)
        index_rows.append(table.assign(**keys))
        momentum_rows.append(
            {
                **keys,
                **segment_momentum(
                    seg,
                    design,
                    point,
                    boot,
                    category_changes.get(row.category_2, np.nan),
                    excl_change,
                ),
            }
        )
        diag_rows.append(
            {
                **keys,
                "status": "ok",
                "rows_used": len(design.y),
                "columns": design.X.shape[1],
                "ref_month": design.ref_month,
                "dropped_collinear": design.n_dropped_collinear,
            }
        )
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  {i + 1:,} / {len(segments):,} segments")

    index = pd.concat(index_rows, ignore_index=True)
    lead = ["brand_family", "category_2", "month"]
    index = index[lead + [c for c in index.columns if c not in lead]]
    return index, pd.DataFrame(momentum_rows), pd.DataFrame(diag_rows)
