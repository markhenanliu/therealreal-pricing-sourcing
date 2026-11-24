import numpy as np
import pandas as pd
import pytest

from trr.sell_metrics import (
    add_sell_metrics,
    build_segment_table,
    estimate_list_date,
    markdown_flag,
    segment_sell_metrics,
)


def _sales(rows):
    """rows: (date, listing_id, price, in_broken_window)."""
    df = pd.DataFrame(rows, columns=["date", "listing_id", "price_usd", "in_broken_window"])
    df["date"] = pd.to_datetime(df["date"])
    df["listing_id"] = df["listing_id"].astype(str)
    return df


def test_list_date_is_first_day_running_max_reaches_id():
    df = _sales(
        [
            ("2025-09-01", 100, 10.0, False),  # day 1 max = 100 -> IDs <= 100 undated
            ("2025-09-02", 200, 10.0, False),  # running max 200
            ("2025-09-03", 150, 10.0, False),  # 150 first reached on 2 Sep
            ("2025-09-03", 300, 10.0, False),  # running max 300 on 3 Sep
            ("2025-09-10", 250, 10.0, False),  # 250 first reached on 3 Sep
            ("2025-09-10", 90, 10.0, False),  # older than the data -> undated
        ]
    )
    est = estimate_list_date(df)
    assert pd.isna(est.iloc[0]) and pd.isna(est.iloc[5])
    assert est.iloc[2] == pd.Timestamp("2025-09-02")
    assert est.iloc[4] == pd.Timestamp("2025-09-03")


def test_dom_never_negative_and_cohort_rules():
    df = _sales(
        [
            ("2025-07-01", 100, 10.0, False),
            ("2025-08-05", 200, 10.0, False),  # listed 5 Aug (own sale) -> dom 0, in cohort
            ("2025-09-20", 199, 10.0, False),  # listed 5 Aug -> dom 46
            ("2026-03-01", 198, 10.0, True),  # broken window -> out of cohort
            ("2025-07-15", 150, 10.0, False),  # listed before Aug 2025 -> out of cohort
        ]
    )
    out = add_sell_metrics(df)
    assert (out["dom"].dropna() >= 0).all()
    assert out["dom"].tolist()[1:3] == [0, 46]
    assert out["in_dom_cohort"].tolist() == [False, True, True, False, False]
    assert out["sold_within_30d"].tolist() == [False, True, False, False, False]


def test_markdown_flag():
    flags = markdown_flag(pd.Series([232.5, 310.0, 99.75, 100.25, 120.4, 0.5]))
    assert flags.tolist() == [True, False, True, True, False, True]


def test_segment_metrics():
    df = _sales(
        [
            ("2025-07-31", 100, 100.0, False),
            ("2025-08-02", 101, 74.25, False),  # A, dom 0, markdown
            ("2025-08-20", 102, 100.0, False),  # A, dom 0
            ("2025-09-30", 103, 100.0, False),
        ]
    )
    df = add_sell_metrics(df)
    # Set the sell columns by hand so the expected segment numbers are easy to read.
    df["dom"] = pd.array([pd.NA, 0, 0, 60], dtype="Int32")
    df["in_dom_cohort"] = [False, True, True, True]
    df["sold_within_30d"] = [False, True, True, False]
    df["is_isolated_abnormal_day"] = [False, False, False, True]
    df["brand_family"] = ["a", "a", "a", "a"]
    df["category_2"] = "handbags"
    t = segment_sell_metrics(df, ["brand_family", "category_2"]).iloc[0]
    assert t["sales"] == 4 and t["dom_sales"] == 3
    assert t["median_dom"] == 0 and np.isclose(t["share_sold_30d"], 2 / 3)
    assert t["median_dom_normal_days"] == 0  # the 60-day sale is on an abnormal day
    assert np.isclose(t["markdown_share"], 0.25)
    assert t["sales_aug_oct_2025"] == 3 and t["sales_aug_oct_2026"] == 0


def test_yoy_growth_and_levels():
    rows = [("2025-08-10", 100 + i, 10.0, False) for i in range(4)]
    rows += [("2026-08-10", 200 + i, 10.0, False) for i in range(6)]
    df = add_sell_metrics(_sales(rows))
    df["is_isolated_abnormal_day"] = False
    df["brand_family"] = "a"
    df["category_2"] = "shoes"
    df["subcategory"] = ["pumps"] * 5 + ["boots"] * 5
    table = build_segment_table(df)
    top = table[table["level"].eq("brand_category")].iloc[0]
    assert np.isclose(top["yoy_growth"], 0.5)
    assert set(table["level"]) == {"brand_category", "brand_subcategory"}
    assert table.loc[table["level"].eq("brand_category"), "subcategory"].isna().all()
    assert table.loc[table["level"].eq("brand_subcategory"), "sales"].sum() == 10


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        add_sell_metrics(pd.DataFrame({"listing_id": ["1"]}))
