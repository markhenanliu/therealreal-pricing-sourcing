"""Tests for the Track B prediction fit (trr.pricing), on synthetic data with known answers."""

import numpy as np
import pandas as pd
import pytest

from trr.pricing import (
    OTHER_BRAND,
    HedonicOLS,
    MedianBaseline,
    add_model_columns,
    check_clean_contract,
    holdout_counts,
    metrics_table,
    price_metrics,
    split_holdout,
)

# Known structure: log price = log 200 + brand + subcategory + 0.10 * years
BRAND_EFFECT = {"chanel": np.log(3.0), "gucci": np.log(1.5), "coach": 0.0}
SUB_EFFECT = {"totes": 0.0, "shoulder-bags": np.log(1.2)}
TREND = 0.10


def make_clean(n_per_cell: int = 30, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """A small table shaped like sales_clean.parquet, Jan 2025 - Oct 2026."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-02-10", "2026-10-17", freq="7D")
    rows = []
    for brand, b in BRAND_EFFECT.items():
        for sub, s in SUB_EFFECT.items():
            for i in range(n_per_cell):
                date = dates[(i * 7 + len(rows)) % len(dates)]
                years = (date - pd.Timestamp("2025-02-10")).days / 365.25
                log_p = np.log(200) + b + s + TREND * years + noise * rng.standard_normal()
                rows.append(
                    {
                        "date": date,
                        "listing_id": str(len(rows)),
                        "title": f"{sub} leather bag",
                        "category_2": "handbags",
                        "subcategory": sub,
                        "brand_clean": brand,
                        "price_usd": float(np.exp(log_p)),
                        "in_broken_window": False,
                        "is_isolated_abnormal_day": False,
                    }
                )
    return pd.DataFrame(rows)


def test_contract_accepts_clean_table():
    check_clean_contract(make_clean(), expected_rows=None)


@pytest.mark.parametrize(
    "breakage, message",
    [
        (lambda d: d.drop(columns="brand_clean"), "missing columns"),
        (lambda d: pd.concat([d, d.iloc[[0]]]), "duplicate listing_id"),
        (lambda d: d.assign(price_usd=d["price_usd"].where(d.index > 0, 0.0)), "price"),
        (lambda d: d.assign(brand_clean=d["brand_clean"].where(d.index > 0, None)), "brand_clean"),
    ],
)
def test_contract_rejects_broken_table(breakage, message):
    with pytest.raises(ValueError, match=message):
        check_clean_contract(breakage(make_clean()), expected_rows=None)


def test_contract_checks_row_count():
    with pytest.raises(ValueError, match="expected"):
        check_clean_contract(make_clean(), expected_rows=5)


def test_model_columns_do_not_touch_track_c_columns():
    raw = make_clean()
    raw.loc[0, "subcategory"] = None
    out = add_model_columns(raw)
    assert out.loc[0, "subcat_key"] == "unknown-handbags"
    assert out["subcategory"].isna().sum() == 1  # original column unchanged
    assert (out["brand_clean"].astype(str) == raw["brand_clean"]).all()
    assert np.allclose(out["log_price"], np.log(raw["price_usd"]))


def test_split_is_chronological_and_disjoint():
    data = add_model_columns(make_clean())
    train, test = split_holdout(data)
    assert train["date"].max() <= pd.Timestamp("2026-06-30")
    assert test["date"].min() > pd.Timestamp("2026-06-30")
    assert len(train) + len(test) == len(data)
    assert set(train["listing_id"]).isdisjoint(test["listing_id"])


def test_holdout_counts_by_price_band():
    train, test = split_holdout(add_model_columns(make_clean()))
    counts = holdout_counts(train, test, "price_band")
    assert counts["train_n"].sum() == len(train)
    assert counts["test_n"].sum() == len(test)
    assert np.isclose(counts["test_share"].sum(), 1)


def test_price_metrics_known_values():
    perfect = price_metrics([100, 200, 400], [100, 200, 400])
    assert perfect["mae_usd"] == 0 and perfect["rmse_log"] == 0 and perfect["r2_log"] == 1
    m = price_metrics([100, 100], [150, 50])
    assert m["mae_usd"] == 50
    assert m["median_ape_pct"] == pytest.approx(50)
    with pytest.raises(ValueError):
        price_metrics([100], [0])


def test_metrics_table_by_segment():
    train, test = split_holdout(add_model_columns(make_clean()))
    pred = {"truth": test["price_usd"].to_numpy(), "flat": np.full(len(test), 300.0)}
    table = metrics_table(test, pred, by="brand_clean")
    assert set(table["model"]) == {"truth", "flat"}
    assert (table.loc[table.model.eq("truth"), "mae_usd"] == 0).all()
    assert table.loc[table.model.eq("truth"), "n"].sum() == len(test)


def test_median_baseline_fallback_order():
    data = add_model_columns(make_clean())
    train, _ = split_holdout(data)
    base = MedianBaseline(min_cell_sales=5).fit(train)
    probe = pd.DataFrame(
        {
            "brand_clean": ["chanel", "new-brand", "new-brand"],
            "subcat_key": ["totes", "totes", "new-sub"],
            "category_2": ["handbags", "handbags", "handbags"],
        }
    )
    pred = base.predict(probe)
    assert list(base.level_) == ["brand x subcategory", "subcategory", "category"]
    chanel_totes = train.loc[
        train.brand_clean.eq("chanel") & train.subcat_key.eq("totes"), "price_usd"
    ].median()
    assert pred[0] == pytest.approx(chanel_totes)
    unseen = MedianBaseline(min_cell_sales=5).fit(train)
    unseen.predict(probe.assign(category_2="rings"))
    assert unseen.level_.iloc[2] == "global"


def test_ols_recovers_known_effects():
    train, test = split_holdout(add_model_columns(make_clean(n_per_cell=40)))
    model = HedonicOLS(min_brand_sales=10).fit(train)
    coefs = model.coefficients().set_index(["term", "level"])["coef"]
    # Reference brand is OTHER_BRAND; all three brands are large enough to be levels,
    # so compare brand differences, which do not depend on the reference.
    diff = coefs[("brand", "chanel")] - coefs[("brand", "coach")]
    assert diff == pytest.approx(np.log(3.0), abs=1e-4)
    assert model.ref_subcat_ in SUB_EFFECT
    sub_level = [s for s in SUB_EFFECT if s != model.ref_subcat_][0]
    expected_sub = SUB_EFFECT[sub_level] - SUB_EFFECT[model.ref_subcat_]
    assert coefs[("subcategory", sub_level)] == pytest.approx(expected_sub, abs=1e-4)
    assert coefs[("trend", "per year")] == pytest.approx(TREND, abs=1e-4)
    # Noise-free data: the future holdout is predicted exactly, by extrapolating the trend.
    assert np.allclose(model.predict(test), test["price_usd"], rtol=1e-3)


def test_ols_pools_small_and_unseen_brands():
    data = add_model_columns(make_clean(n_per_cell=40))
    train, test = split_holdout(data)
    model = HedonicOLS(min_brand_sales=10_000).fit(train)  # every brand too small
    assert len(model.brands_) == 0
    assert model.describe()["brand_reference"] == OTHER_BRAND
    pred = model.predict(test.assign(brand_clean="never-seen"))
    assert np.isfinite(pred).all()


def test_ols_cell_terms_skip_each_brands_reference_cell():
    train, test = split_holdout(add_model_columns(make_clean(n_per_cell=40, noise=0.05)))
    model = HedonicOLS(min_brand_sales=10, min_cell_sales=5).fit(train)
    # 3 brands x 2 subcategories, minus one reference cell per brand.
    assert len(model.cells_) == 3
    assert np.isfinite(model.predict(test)).all()


def test_ols_extra_feature_gets_its_coefficient():
    data = add_model_columns(make_clean(n_per_cell=40))
    # A made-up title attribute worth +25% on half the rows.
    flag = (data.index % 2).astype(float)
    data = data.assign(is_large=flag, price_usd=data["price_usd"] * np.where(flag == 1, 1.25, 1))
    data["log_price"] = np.log(data["price_usd"])
    train, _ = split_holdout(data)
    model = HedonicOLS(min_brand_sales=10, feature_cols=("is_large",)).fit(train)
    coefs = model.coefficients().set_index(["term", "level"])["coef"]
    assert coefs[("feature", "is_large")] == pytest.approx(np.log(1.25), abs=1e-4)


def test_title_ridge_terms_align_with_vocabulary():
    from trr.pricing import TitleRidgeBenchmark

    rows = make_clean(n_per_cell=40)
    rows["title"] = np.where(rows.index % 2, "mini croc bag", "canvas tote")
    rows["price_usd"] *= np.where(rows.index % 2, 4.0, 1.0)
    train, _ = split_holdout(add_model_columns(rows))
    model = TitleRidgeBenchmark(min_brand_sales=10, min_df=1, alpha=1.0).fit(train)
    terms = model.top_title_terms(n=2)
    assert terms["title_term"].iloc[0] in {"croc", "mini", "mini croc", "croc bag"}
    assert terms["ridge_weight"].iloc[0] > 0 > terms["ridge_weight"].iloc[-1]


def test_indicator_ignores_unseen_values_without_warning():
    import warnings

    from trr.pricing import _indicator

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = _indicator(pd.Series(["a", "zzz", "b"]), pd.Index(["a", "b"]))
    assert m.toarray().tolist() == [[1, 0], [0, 0], [0, 1]]


def test_brand_col_switches_the_brand_used():
    data = add_model_columns(make_clean(n_per_cell=40))
    # A coarser brand key: chanel and gucci share one family.
    data["brand_family"] = data["brand_clean"].astype(str).replace({"gucci": "chanel"})
    train, _ = split_holdout(data)
    model = HedonicOLS(min_brand_sales=10, brand_col="brand_family").fit(train)
    assert set(model.brands_) == {"chanel", "coach"}
    base = MedianBaseline(min_cell_sales=5, brand_col="brand_family").fit(train)
    assert all(k.split("|")[0] in {"chanel", "coach"} for k in base.cell_.index)


def test_reference_ratio_against_named_brand():
    from trr.pricing import reference_ratio

    train, _ = split_holdout(add_model_columns(make_clean(n_per_cell=40)))
    coefs = HedonicOLS(min_brand_sales=10).fit(train).coefficients()
    ratio = reference_ratio(coefs, "coach")
    assert ratio["coach"] == pytest.approx(1.0)
    assert ratio["chanel"] == pytest.approx(3.0, rel=1e-3)
    with pytest.raises(KeyError):
        reference_ratio(coefs, "hermes")


def test_join_title_features_contract(tmp_path):
    from trr.pricing import join_title_features, load_title_features, title_feature_columns

    clean = add_model_columns(make_clean())
    tf = pd.DataFrame(
        {
            "listing_id": clean["listing_id"],
            "brand_family": clean["brand_clean"].astype(str),
            "brand_recovered": clean["brand_clean"].astype(str),
            "tf_material_exotic": (clean.index % 3 == 0).astype("int8"),
            "tf_log_carat": 0.0,
        }
    )
    path = tmp_path / "title_features.parquet"
    tf.to_parquet(path, index=False)
    loaded = load_title_features(path, expected_rows=len(clean))
    joined = join_title_features(clean, loaded)
    assert len(joined) == len(clean)
    assert title_feature_columns(joined) == ["tf_material_exotic", "tf_log_carat"]
    assert (joined["brand_clean"].astype(str) == clean["brand_clean"].astype(str)).all()

    with pytest.raises(ValueError, match="no title-feature row"):
        join_title_features(clean, loaded.iloc[1:])
    with pytest.raises(ValueError, match="duplicate"):
        pd.concat([tf, tf.iloc[[0]]]).to_parquet(path, index=False)
        load_title_features(path, expected_rows=None)
    with pytest.raises(ValueError, match="missing values"):
        tf.assign(tf_log_carat=np.where(tf.index == 0, np.nan, 0.0)).to_parquet(path, index=False)
        load_title_features(path, expected_rows=None)


def test_sparse_numeric_block_matches_dense():
    from trr.pricing import _numeric_block

    frame = pd.DataFrame({"a": [0, 1, 0, 2], "b": [0.5, 0, 0, 0], "c": [0, 0, 0, 0]})
    assert np.allclose(_numeric_block(frame, ["a", "b", "c"]).toarray(), frame.to_numpy())
