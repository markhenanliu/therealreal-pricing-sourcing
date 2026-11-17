"""Reproducible sold-price prediction and quality-adjusted brand price indices.

Both models describe prices in the observed sold-listing sample. They do not
estimate a causal effect of changing a listing's asking price.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from trr.config import GENERIC_BRAND_SLUGS, INTERIM_DIR, RAW_DIR

CLEAN_FILE = INTERIM_DIR / "sales_clean.parquet"

BASE_DATE = pd.Timestamp("2025-02-10")
TRAIN_END = pd.Timestamp("2026-06-30")
INDEX_BASE_MONTH = "2025-03"
REQUIRED = {"date", "listing_id", "title", "category_2", "subcategory", "brand_slug", "price_usd"}


def load_pricing_sample(
    source: Path | None = None, sample_modulus: int = 8
) -> pd.DataFrame:
    """Load a deterministic listing-level sample from clean or raw parquet files.

    The hash filter keeps every occurrence of a sampled listing ID, so later
    deduplication is independent of which occurrence happened to be sampled.
    Set ``sample_modulus=1`` to use every listing. Sampling is for bounded
    memory, not a substitute for a population-weighted estimate.
    """
    if sample_modulus < 1:
        raise ValueError("sample_modulus must be >= 1")
    if source is None:
        source = CLEAN_FILE if CLEAN_FILE.exists() else RAW_DIR
    source = Path(source)
    paths = sorted(source.glob("part-*.parquet")) if source.is_dir() else [source]
    if not paths or not all(path.is_file() for path in paths):
        raise FileNotFoundError(f"No parquet source found at {source}")
    con = duckdb.connect()
    try:
        source_sql = "read_parquet(?)"
        schema = set(
            con.execute(f"DESCRIBE SELECT * FROM {source_sql}", [list(map(str, paths))])
            .fetchdf()["column_name"]
        )
        missing = REQUIRED - schema
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        sql = f"""
            SELECT date, listing_id, title, category_2, subcategory,
                   brand_slug, price_usd
            FROM {source_sql}
            WHERE price_usd > 0
              AND hash(listing_id) % ? = 0
        """
        return con.execute(sql, [list(map(str, paths)), sample_modulus]).fetchdf()
    finally:
        con.close()


def prepare_pricing_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the first observed positive-price sale for each listing ID."""
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.loc[data["date"].notna() & data["listing_id"].notna() & (data["price_usd"] > 0)]
    data = data.sort_values(["listing_id", "date"], kind="stable").drop_duplicates("listing_id")
    data["title"] = data["title"].fillna("").astype(str)
    for name in ("category_2", "subcategory", "brand_slug"):
        data[name] = data[name].fillna("unknown").astype(str).str.strip().str.lower()
        data.loc[data[name].eq(""), name] = "unknown"
    data["brand_clean"] = data["brand_slug"].where(
        ~data["brand_slug"].isin(GENERIC_BRAND_SLUGS), "unbranded"
    )
    data["month"] = data["date"].dt.strftime("%Y-%m")
    data["days_since_start"] = (data["date"] - BASE_DATE).dt.days.astype(float)
    data["log_price"] = np.log(data["price_usd"].astype(float))
    return data.reset_index(drop=True)


def _text(min_df: int, max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        min_df=min_df,
        max_features=max_features,
        ngram_range=(1, 2),
        strip_accents="unicode",
        sublinear_tf=True,
        dtype=np.float32,
    )


def make_price_model(min_df: int = 5, max_text_features: int = 3000) -> Pipeline:
    """Sparse hedonic Ridge model with a linear calendar trend for future dates."""
    features = ColumnTransformer(
        [
            ("title", _text(min_df, max_text_features), "title"),
            (
                "item",
                OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                ["brand_clean", "category_2", "subcategory"],
            ),
            ("time", StandardScaler(with_mean=False), ["days_since_start"]),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline([("features", features), ("model", Ridge(alpha=20.0, solver="lsqr"))])


def predict_prices(model: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Undo the log transformation while bounding numeric overflow."""
    return np.exp(np.clip(model.predict(frame), -20, 20))


def baseline_prices(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Brand × category median, then category median, then global median."""
    pair = train.groupby(["brand_clean", "category_2"])["price_usd"].median()
    category = train.groupby("category_2")["price_usd"].median()
    result = test.set_index(["brand_clean", "category_2"]).index.map(pair)
    result = pd.Series(result, index=test.index, dtype=float)
    result = result.fillna(test["category_2"].map(category))
    return result.fillna(train["price_usd"].median()).to_numpy()


def price_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "median_absolute_pct_error": float(np.median(np.abs(predicted / actual - 1)) * 100),
        "rmse_log": float(np.sqrt(mean_squared_error(np.log(actual), np.log(predicted)))),
    }


def fit_price_prediction(
    data: pd.DataFrame, train_end: pd.Timestamp = TRAIN_END, test_end: pd.Timestamp | None = None
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    """Fit on past sales; return model, holdout predictions, and baseline metrics."""
    train_end = pd.Timestamp(train_end)
    train = data.loc[data["date"] <= train_end]
    test = data.loc[data["date"] > train_end]
    if test_end is not None:
        test = test.loc[test["date"] <= pd.Timestamp(test_end)]
    if train.empty or test.empty:
        raise ValueError("Both training and future holdout rows are required")
    model = make_price_model()
    model.fit(train, train["log_price"])
    output = test[["date", "listing_id", "brand_clean", "category_2", "price_usd"]].copy()
    output["predicted_usd"] = predict_prices(model, test)
    output["baseline_usd"] = baseline_prices(train, test)
    metrics = pd.DataFrame(
        [
            {
                "model": label,
                "segment": segment,
                "n": len(group),
                **price_metrics(group["price_usd"], group[column]),
            }
            for segment, group in [("all", output), *list(output.groupby("category_2"))]
            for label, column in [
                ("hedonic", "predicted_usd"),
                ("brand_category_median", "baseline_usd"),
            ]
        ]
    )
    return model, output, metrics


def make_index_model(min_df: int = 3, max_text_features: int = 1500) -> Pipeline:
    """Additive log-price model with month fixed effects for one brand."""
    features = ColumnTransformer(
        [
            ("title", _text(min_df, max_text_features), "title"),
            ("item", OneHotEncoder(handle_unknown="ignore"), ["category_2", "subcategory"]),
            ("month", OneHotEncoder(handle_unknown="ignore"), ["month"]),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline([("features", features), ("model", Ridge(alpha=5.0, solver="lsqr"))])


def fit_brand_indices(
    data: pd.DataFrame,
    brands: list[str],
    base_month: str = INDEX_BASE_MONTH,
    min_month_sales: int = 30,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Estimate within-brand month effects relative to a fixed base month.

    This is a regularized hedonic index. It adjusts for observed title and
    category attributes, but cannot adjust for absent condition or inventory.
    Months with fewer than ``min_month_sales`` sampled sales are omitted.
    """
    rows: list[dict] = []
    models: dict[str, Pipeline] = {}
    for brand in brands:
        brand_data = data.loc[data["brand_clean"].eq(brand)].copy()
        counts = brand_data["month"].value_counts()
        valid_months = counts[counts >= min_month_sales].index
        brand_data = brand_data.loc[brand_data["month"].isin(valid_months)]
        if base_month not in valid_months or brand_data["month"].nunique() < 2:
            continue
        model = make_index_model()
        model.fit(brand_data, brand_data["log_price"])
        names = model.named_steps["features"].get_feature_names_out()
        coefs = pd.Series(model.named_steps["model"].coef_, index=names)
        base_key = f"month__month_{base_month}"
        base_coef = float(coefs[base_key])
        base_median = brand_data.loc[brand_data["month"].eq(base_month), "price_usd"].median()
        monthly = brand_data.groupby("month")["price_usd"].agg(["size", "median"])
        for month, record in monthly.iterrows():
            month_coef = float(coefs[f"month__month_{month}"])
            rows.append(
                {
                    "brand": brand,
                    "month": month,
                    "sample_sales": int(record["size"]),
                    "hedonic_index": float(100 * np.exp(month_coef - base_coef)),
                    "naive_median_index": float(100 * record["median"] / base_median),
                    "base_month": base_month,
                }
            )
        models[brand] = model
    if not rows:
        raise ValueError("No brand has sufficient monthly sales for the chosen base month")
    return pd.DataFrame(rows).sort_values(["brand", "month"]).reset_index(drop=True), models
