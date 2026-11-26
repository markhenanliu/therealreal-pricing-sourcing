"""Track B, prediction fit: sold-price baseline, metrics and interpretable OLS (notebook 04).

Everything here describes Grips Intelligence's estimates of *sold* listings. A model
of sold prices is not the causal effect of changing an asking price, and it says
nothing about items that did not sell.

Data contract
-------------
The only sale-level input is Track C's ``data/interim/sales_clean.parquet``
(notebook 02). This module does **not** deduplicate, drop prices or redefine
``brand_clean``; it checks the contract and stops if it is broken. Model inputs
are derived columns (``brand_key``, ``subcat_key``, ``years``, ``log_price``),
so the original columns stay as Track C wrote them.

Evaluation
----------
Chronological holdout: train on sales dated up to ``TRAIN_END`` (30 Jun 2026),
test on 1 Jul - 17 Oct 2026. Each listing appears once in the clean table, so
train and test listing IDs are disjoint by construction (checked anyway).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge

from trr.config import INTERIM_DIR, PROCESSED_DIR

CLEAN_FILE = INTERIM_DIR / "sales_clean.parquet"
TITLE_FEATURES_FILE = PROCESSED_DIR / "title_features.parquet"  # notebook 03 (Track A)
EXPECTED_CLEAN_ROWS = 3_200_268  # notebook 02, 17 Nov 2026

BASE_DATE = pd.Timestamp("2025-02-10")  # first day in the data; trend is years since then
TRAIN_END = pd.Timestamp("2026-06-30")  # inclusive

REQUIRED_COLUMNS = (
    "date",
    "listing_id",
    "title",
    "category_2",
    "subcategory",
    "brand_clean",
    "price_usd",
    "in_broken_window",
    "is_isolated_abnormal_day",
)

# Price bands for error diagnostics (USD, left-closed). Bands use the *observed* price,
# so they describe where errors are large; they are never a model input.
PRICE_BANDS = (0, 100, 250, 500, 1_000, 2_500, 5_000, np.inf)
PRICE_BAND_LABELS = ("<$100", "$100-250", "$250-500", "$500-1k", "$1k-2.5k", "$2.5k-5k", "$5k+")

OTHER_BRAND = "other-brand"


# --------------------------------------------------------------------------- data


def check_clean_contract(df: pd.DataFrame, expected_rows: int | None = EXPECTED_CLEAN_ROWS) -> None:
    """Raise ``ValueError`` if the clean table is not what notebook 02 promises.

    Checks: required columns, row count (if ``expected_rows`` is given), one row per
    ``listing_id``, positive finite price, and no missing date or ``brand_clean``.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Clean table is missing columns: {missing}")
    problems = []
    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"{len(df):,} rows, expected {expected_rows:,}")
    if not df["listing_id"].is_unique:
        problems.append(f"{df['listing_id'].duplicated().sum():,} duplicate listing_id")
    price = df["price_usd"]
    if not (np.isfinite(price) & (price > 0)).all():
        problems.append("non-positive or missing price_usd")
    for col in ("date", "brand_clean", "listing_id"):
        if df[col].isna().any():
            problems.append(f"missing {col}")
    if problems:
        raise ValueError("Clean-table contract broken: " + "; ".join(problems))


def load_clean_pricing(
    path: Path = CLEAN_FILE,
    expected_rows: int | None = EXPECTED_CLEAN_ROWS,
    columns: tuple[str, ...] = REQUIRED_COLUMNS,
) -> pd.DataFrame:
    """Load Track C's clean table (needed columns only), check it, add model columns."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run notebooks/02_data_quality.ipynb first.")
    df = pd.read_parquet(path, columns=list(columns))
    check_clean_contract(df, expected_rows=expected_rows)
    return add_model_columns(df)


def add_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add model inputs without changing Track C's columns.

    - ``subcat_key``: ``subcategory``, or ``unknown-<category_2>`` when it is missing
      (0.4% of rows), so a missing subcategory still carries its category.
    - ``years``: years since ``BASE_DATE`` (linear trend; extrapolates to future months).
    - ``month``: ``YYYY-MM`` of the crawl date (for diagnostics and, later, the index fit).
    - ``log_price``: natural log of ``price_usd``.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    cat2 = out["category_2"].astype("string").fillna("unknown")
    sub = out["subcategory"].astype("string")
    out["subcat_key"] = sub.fillna("unknown-" + cat2).astype("category")
    out["category_2"] = cat2.astype("category")
    out["brand_clean"] = out["brand_clean"].astype("category")
    out["years"] = (out["date"] - BASE_DATE).dt.days.astype(float) / 365.25
    out["month"] = out["date"].dt.strftime("%Y-%m")
    out["log_price"] = np.log(out["price_usd"].astype(float))
    return out


def load_title_features(
    path: Path = TITLE_FEATURES_FILE,
    extra_columns: tuple[str, ...] = ("brand_family", "brand_recovered"),
    expected_rows: int | None = EXPECTED_CLEAN_ROWS,
) -> pd.DataFrame:
    """Load Track A's ``title_features.parquet``: ``listing_id``, ``extra_columns``, ``tf_*``.

    Checks the notebook 03 contract: one row per ``listing_id``, the expected row count,
    and no missing values in the ``tf_`` columns.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run notebooks/03_title_features.ipynb first.")
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    tf_cols = [c for c in names if c.startswith("tf_")]
    tf = pd.read_parquet(path, columns=["listing_id", *extra_columns, *tf_cols])
    problems = []
    if expected_rows is not None and len(tf) != expected_rows:
        problems.append(f"{len(tf):,} rows, expected {expected_rows:,}")
    if not tf["listing_id"].is_unique:
        problems.append("duplicate listing_id")
    if tf[tf_cols].isna().any().any():
        problems.append("missing values in tf_ columns")
    if problems:
        raise ValueError("Title-feature contract broken: " + "; ".join(problems))
    for col in extra_columns:
        tf[col] = tf[col].astype("category")
    return tf


def title_feature_columns(df: pd.DataFrame) -> list[str]:
    """The model-ready ``tf_`` columns of a frame, in order."""
    return [c for c in df.columns if c.startswith("tf_")]


def join_title_features(df: pd.DataFrame, tf: pd.DataFrame) -> pd.DataFrame:
    """Join title features onto the clean table, one-to-one on ``listing_id``.

    Every clean listing must have a feature row; the clean table's own columns
    (including ``brand_clean``) are left unchanged.
    """
    clash = (set(df.columns) & set(tf.columns)) - {"listing_id"}
    if clash:
        raise ValueError(f"Columns on both sides of the join: {sorted(clash)}")
    out = df.merge(tf, on="listing_id", how="left", validate="1:1", indicator=True)
    unmatched = int((out.pop("_merge") != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched:,} clean listings have no title-feature row")
    return out


def split_holdout(
    df: pd.DataFrame, train_end: pd.Timestamp = TRAIN_END
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: ``date <= train_end`` for training, later dates for testing."""
    train_end = pd.Timestamp(train_end)
    is_train = df["date"] <= train_end
    train, test = df.loc[is_train], df.loc[~is_train]
    if train.empty or test.empty:
        raise ValueError("Both training and future holdout rows are required")
    if not set(train["listing_id"]).isdisjoint(test["listing_id"]):
        raise ValueError("A listing_id appears in both train and test")
    return train, test


def price_band(price: pd.Series) -> pd.Series:
    """Observed-price band label (for diagnostics only)."""
    return pd.cut(price, bins=PRICE_BANDS, labels=PRICE_BAND_LABELS, right=False)


def holdout_counts(train: pd.DataFrame, test: pd.DataFrame, by: str) -> pd.DataFrame:
    """Row counts and shares of train and test by ``by`` (a column or ``'price_band'``)."""

    def counts(frame: pd.DataFrame) -> pd.Series:
        key = price_band(frame["price_usd"]) if by == "price_band" else frame[by]
        return key.value_counts(sort=False)

    out = pd.DataFrame({"train_n": counts(train), "test_n": counts(test)}).fillna(0).astype(int)
    out["train_share"] = out["train_n"] / out["train_n"].sum()
    out["test_share"] = out["test_n"] / out["test_n"].sum()
    out.index.name = by
    if by != "price_band":
        out = out.sort_values("train_n", ascending=False)
    return out


# ------------------------------------------------------------------------ metrics


def price_metrics(actual, predicted) -> dict[str, float]:
    """Holdout metrics.

    - ``mae_usd``: mean absolute error in dollars.
    - ``median_ape_pct``: median absolute percentage error, |pred / actual - 1|, in %.
    - ``rmse_log``: root mean squared error of log price.
    - ``r2_log``: R² of log price (1 - SSE / total sum of squares around the test mean).
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("actual and predicted must be non-empty and the same shape")
    if (actual <= 0).any() or (predicted <= 0).any():
        raise ValueError("prices must be positive")
    la, lp = np.log(actual), np.log(predicted)
    sse = float(np.sum((la - lp) ** 2))
    sst = float(np.sum((la - la.mean()) ** 2))
    return {
        "mae_usd": float(np.mean(np.abs(actual - predicted))),
        "median_ape_pct": float(np.median(np.abs(predicted / actual - 1)) * 100),
        "rmse_log": float(np.sqrt(sse / actual.size)),
        "r2_log": float(1 - sse / sst) if sst > 0 else float("nan"),
    }


def metrics_table(
    test: pd.DataFrame, predictions: dict[str, np.ndarray], by: str | None = None
) -> pd.DataFrame:
    """Metrics for each model, overall (``by=None``) or by a column / ``'price_band'``."""
    if by is None:
        groups = [("all", np.arange(len(test)))]
    else:
        key = price_band(test["price_usd"]) if by == "price_band" else test[by]
        key = pd.Series(np.asarray(key), index=np.arange(len(test)))
        groups = [
            (g, idx.to_numpy())
            for g, idx in key.groupby(key, observed=True, sort=True).groups.items()
        ]
    actual = test["price_usd"].to_numpy()
    rows = []
    for segment, idx in groups:
        for model, pred in predictions.items():
            rows.append(
                {
                    "segment": segment,
                    "model": model,
                    "n": len(idx),
                    **price_metrics(actual[idx], np.asarray(pred)[idx]),
                }
            )
    out = pd.DataFrame(rows)
    if by is not None:
        out = out.rename(columns={"segment": by})
    return out


# ----------------------------------------------------------------------- baseline


@dataclass
class MedianBaseline:
    """Training-period median price with fallbacks.

    Level 1: brand (``brand_col``, default ``brand_clean``) × ``subcat_key`` median, if
    the cell has at least ``min_cell_sales`` training sales. Then the ``subcat_key``
    median, then the ``category_2`` median, then the global median. ``level_``
    records which level priced each row of the last ``predict`` call.
    """

    min_cell_sales: int = 20
    brand_col: str = "brand_clean"
    cell_: pd.Series = field(init=False, repr=False)
    subcat_: pd.Series = field(init=False, repr=False)
    category_: pd.Series = field(init=False, repr=False)
    global_: float = field(init=False)
    level_: pd.Series = field(init=False, repr=False)

    def fit(self, train: pd.DataFrame) -> MedianBaseline:
        def medians(keys: list[str]) -> pd.Series:
            g = train.groupby(keys, observed=True)["price_usd"]
            stats = g.agg(["median", "size"])
            return stats.loc[stats["size"] >= self.min_cell_sales, "median"]

        cell = medians([self.brand_col, "subcat_key"])
        cell.index = cell.index.map(lambda t: f"{t[0]}|{t[1]}")
        self.cell_ = cell
        self.subcat_ = medians(["subcat_key"])
        self.category_ = train.groupby("category_2", observed=True)["price_usd"].median()
        self.global_ = float(train["price_usd"].median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        brand = frame[self.brand_col].astype(str)
        sub = frame["subcat_key"].astype(str)
        levels = [
            ("brand x subcategory", (brand + "|" + sub).map(self.cell_)),
            ("subcategory", sub.map(self.subcat_)),
            ("category", frame["category_2"].astype(str).map(self.category_)),
        ]
        pred = pd.Series(np.nan, index=frame.index)
        level = pd.Series("global", index=frame.index, dtype=object)
        for name, values in levels:
            fill = pred.isna() & values.notna()
            pred[fill] = values[fill]
            level[fill] = name
        self.level_ = level
        return pred.fillna(self.global_).to_numpy(dtype=float)


# --------------------------------------------------------------------------- OLS


def _indicator(values: pd.Series, vocab: pd.Index) -> sp.csr_matrix:
    """Sparse 0/1 matrix with one column per ``vocab`` entry; other values are all-zero."""
    codes = vocab.get_indexer(values.astype(str))  # -1 for values not in vocab
    rows = np.flatnonzero(codes >= 0)
    return sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, codes[rows])),
        shape=(len(values), len(vocab)),
    )


def _numeric_block(frame: pd.DataFrame, cols: list[str]) -> sp.csr_matrix:
    """Sparse matrix of numeric columns, built one column at a time.

    Title-feature columns are mostly zero; converting 130+ of them to one dense
    float array first would need over 1 GB for the training set.
    """
    rows, cols_idx, vals = [], [], []
    for j, col in enumerate(cols):
        values = frame[col].to_numpy(dtype=np.float32)
        nz = np.flatnonzero(values)
        rows.append(nz)
        cols_idx.append(np.full(len(nz), j, dtype=np.int32))
        vals.append(values[nz])
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols_idx))),
        shape=(len(frame), len(cols)),
    )


def reference_ratio(coefs: pd.DataFrame, level: str, term: str = "brand") -> pd.Series:
    """Price ratios of every ``term`` level against a named ``level`` (e.g. ``coach``).

    Uses ``HedonicOLS.coefficients()``; the ratio of two levels does not depend on
    which level the model used as its reference.
    """
    sub = coefs.loc[coefs["term"].eq(term)].set_index("level")["coef"]
    if level not in sub.index:
        raise KeyError(f"{level!r} is not a {term} level of this model")
    return np.exp(sub - sub[level]).rename(f"ratio_vs_{level}")


@dataclass
class HedonicOLS:
    """Interpretable OLS on log sold price.

    ``log price = a + brand + subcategory [+ brand × subcategory] + b · years``

    - **Brand**: one indicator per brand with at least ``min_brand_sales`` training
      sales. Smaller brands, and brands first seen in the test period, share the
      reference level ``other-brand``. ``unknown`` and ``unbranded`` are kept as
      their own levels (if large enough), so their coefficients are visible.
    - **Subcategory**: one indicator per ``subcat_key``; the most common one in
      training is the reference.
    - **Brand × subcategory** (optional, ``min_cell_sales`` not None): deviation of a
      cell from the additive brand + subcategory price, for cells with at least
      ``min_cell_sales`` training sales. Each brand's largest cell is its
      reference, so the cell terms do not duplicate the brand indicator.
    - **Trend**: ``years`` since 10 Feb 2025; the only time input, so the model can
      score future months.
    - **Extra features** (``feature_cols``): numeric or 0/1 columns already on the
      frame, e.g. Track A's ``tf_`` title attributes (``join_title_features``). Each
      gets one coefficient.
    - ``brand_col``: which brand column to use (``brand_clean`` or ``brand_family``).

    A coefficient ``c`` means a price ratio of ``exp(c)`` against the reference,
    holding the other inputs fixed. ``exp(prediction)`` estimates the conditional
    *median* sold price, which matches the median baseline.
    """

    min_brand_sales: int = 100
    min_cell_sales: int | None = None
    feature_cols: tuple[str, ...] = ()
    brand_col: str = "brand_clean"
    brands_: pd.Index = field(init=False, repr=False)
    subcats_: pd.Index = field(init=False, repr=False)
    cells_: pd.Index = field(init=False, repr=False)
    ref_subcat_: str = field(init=False)
    model_: LinearRegression = field(init=False, repr=False)

    def _brand_key(self, frame: pd.DataFrame) -> pd.Series:
        brand = frame[self.brand_col].astype(str)
        return brand.where(brand.isin(self.brands_), OTHER_BRAND)

    def _design(self, frame: pd.DataFrame) -> sp.csr_matrix:
        brand = self._brand_key(frame)
        blocks = [
            _indicator(brand, self.brands_),
            _indicator(frame["subcat_key"], self.subcats_),
        ]
        if self.min_cell_sales is not None:
            cell = brand + "|" + frame["subcat_key"].astype(str)
            blocks.append(_indicator(cell, self.cells_))
        blocks.append(_numeric_block(frame, ["years", *self.feature_cols]))
        return sp.hstack(blocks, format="csr")

    def fit(self, train: pd.DataFrame) -> HedonicOLS:
        self._fit_levels(train)
        self.model_ = LinearRegression().fit(self._design(train), train["log_price"].to_numpy())
        return self

    def _fit_levels(self, train: pd.DataFrame) -> None:
        """Choose brand, subcategory and cell levels from training counts only."""
        counts = train[self.brand_col].astype(str).value_counts()
        self.brands_ = pd.Index(sorted(counts.index[counts >= self.min_brand_sales]))
        sub_counts = train["subcat_key"].astype(str).value_counts()
        self.ref_subcat_ = str(sub_counts.index[0])
        self.subcats_ = pd.Index(sorted(s for s in sub_counts.index if s != self.ref_subcat_))
        self.cells_ = pd.Index([])
        if self.min_cell_sales is not None:
            brand = self._brand_key(train)
            cell_counts = (
                pd.DataFrame({"brand": brand, "sub": train["subcat_key"].astype(str).to_numpy()})
                .groupby(["brand", "sub"])
                .size()
                .rename("n")
                .reset_index()
            )
            cell_counts = cell_counts[cell_counts["brand"] != OTHER_BRAND]
            largest = cell_counts.sort_values("n").groupby("brand").tail(1)
            keep = cell_counts[
                (cell_counts["n"] >= self.min_cell_sales) & ~cell_counts.index.isin(largest.index)
            ]
            self.cells_ = pd.Index(sorted(keep["brand"] + "|" + keep["sub"]))

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._design(frame))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predicted sold price in USD (``exp`` of the log prediction, bounded)."""
        return np.exp(np.clip(self.predict_log(frame), -20, 20))

    def coefficients(self) -> pd.DataFrame:
        """Coefficients with term type, level, and price ratio ``exp(coef)``."""
        names = (
            [("brand", b) for b in self.brands_]
            + [("subcategory", s) for s in self.subcats_]
            + [("brand x subcategory", c) for c in self.cells_]
            + [("trend", "per year")]
            + [("feature", c) for c in self.feature_cols]
        )
        out = pd.DataFrame(names, columns=["term", "level"])
        out["coef"] = self.model_.coef_
        out["price_ratio"] = np.exp(out["coef"])
        return out

    def describe(self) -> dict[str, object]:
        return {
            "brand_levels": len(self.brands_),
            "brand_reference": OTHER_BRAND,
            "subcategory_levels": len(self.subcats_),
            "subcategory_reference": self.ref_subcat_,
            "cell_terms": len(self.cells_),
            "intercept": float(self.model_.intercept_),
        }


@dataclass
class TitleRidgeBenchmark(HedonicOLS):
    """``HedonicOLS`` inputs plus TF-IDF title words, fitted with Ridge.

    A benchmark for how much the title text adds, not an interpretable model:
    Ridge shrinks every coefficient, so they are not OLS effects. It sets the target
    that the interpretable OLS with Track A's ``tf_`` attributes is compared against.
    """

    alpha: float = 10.0
    min_df: int = 20
    max_text_features: int = 5_000
    text_: TfidfVectorizer = field(init=False, repr=False)

    def _full_design(self, frame: pd.DataFrame) -> sp.csr_matrix:
        text = self.text_.transform(frame["title"].fillna("").astype(str))
        return sp.hstack([self._design(frame), text], format="csr")

    def fit(self, train: pd.DataFrame) -> TitleRidgeBenchmark:
        self._fit_levels(train)
        self.text_ = TfidfVectorizer(
            min_df=self.min_df,
            max_features=self.max_text_features,
            ngram_range=(1, 2),
            strip_accents="unicode",
            sublinear_tf=True,
            dtype=np.float32,
        ).fit(train["title"].fillna("").astype(str))
        self.model_ = Ridge(alpha=self.alpha, solver="sparse_cg").fit(
            self._full_design(train), train["log_price"].to_numpy()
        )
        return self

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._full_design(frame))

    def coefficients(self) -> pd.DataFrame:
        raise NotImplementedError("Ridge coefficients are shrunken; use HedonicOLS for effects")

    def top_title_terms(self, n: int = 25) -> pd.DataFrame:
        """Title words/pairs with the largest positive and negative Ridge weights.

        A diagnostic for which words carry price signal (input for Track A's keyword
        dictionaries), not a set of price effects: weights are shrunken and
        correlated words share credit.
        """
        n_structured = (
            len(self.brands_) + len(self.subcats_) + len(self.cells_) + 1 + len(self.feature_cols)
        )
        weights = pd.Series(
            self.model_.coef_[n_structured:], index=self.text_.get_feature_names_out()
        ).sort_values()
        out = pd.concat([weights.tail(n)[::-1], weights.head(n)])
        return out.rename("ridge_weight").rename_axis("title_term").reset_index()
