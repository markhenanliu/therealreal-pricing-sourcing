import numpy as np
import pandas as pd
import pytest

from trr.cleaning import (
    clean_brand,
    clean_sales,
    daily_counts,
    dedupe_listings,
    find_broken_window,
    flag_abnormal_days,
    load_broken_window,
    save_broken_window,
)
from trr.config import BROKEN_WINDOW, RAW_DIR

D = pd.Timestamp


def _raw(rows):
    """Small raw-like frame: (date, listing_id, brand_slug, price_usd)."""
    df = pd.DataFrame(rows, columns=["date", "listing_id", "brand_slug", "price_usd"])
    df["date"] = pd.to_datetime(df["date"])
    df["title"] = "Bag"
    return df


def test_dedupe_keeps_earliest_date_and_all_columns():
    raw = _raw(
        [
            ("2026-03-06", "100", "chanel", 500.0),
            ("2026-03-02", "100", "chanel", 450.0),
            ("2026-03-02", "99", "gucci", 300.0),
        ]
    )
    out = dedupe_listings(raw)
    assert list(out.columns) == list(raw.columns)
    assert out["listing_id"].is_unique and len(out) == 2
    kept = out.set_index("listing_id").loc["100"]
    assert kept["date"] == D("2026-03-02") and kept["price_usd"] == 450.0
    # sorted by date, then numeric id ("99" before "100")
    assert list(out["listing_id"]) == ["99", "100"]


def test_clean_brand_matches_track_b_rule():
    s = pd.Series([None, "  ", "Ring", "earrings", " Chanel ", "louis-vuitton", np.nan])
    expected = ["unknown", "unknown", "unbranded", "unbranded", "chanel", "louis-vuitton"]
    assert clean_brand(s).tolist() == expected + ["unknown"]


def test_daily_counts_fills_missing_days():
    raw = _raw([("2026-01-01", "1", "a", 1.0), ("2026-01-03", "2", "a", 1.0)])
    counts = daily_counts(raw)
    assert counts.tolist() == [1, 0, 1]


def test_flag_abnormal_days_rule():
    idx = pd.date_range("2026-01-01", periods=60)
    counts = pd.Series(100, index=idx)
    counts.iloc[30] = 0  # missing
    counts.iloc[31] = 300  # spike > 200%
    counts.iloc[32] = 40  # dip < 50%
    counts.iloc[33] = 150  # within band
    flags = flag_abnormal_days(counts)
    assert flags["is_abnormal"].iloc[30:34].tolist() == [True, True, True, False]
    assert flags["is_abnormal"].sum() == 3


def test_find_broken_window_merges_clusters_touching_period():
    abnormal = pd.to_datetime(
        [
            "2026-01-05",
            "2026-01-29",
            "2026-02-02",
            "2026-02-20",
            "2026-04-28",
            "2026-05-03",
            "2026-06-01",
        ]
    )
    period = (D("2026-02-01"), D("2026-04-30"))
    # 29 Jan joins the 2 Feb cluster (4 days apart); 3 May joins 28 Apr; 5 Jan and 1 Jun don't.
    assert find_broken_window(abnormal, period) == (D("2026-01-29"), D("2026-05-03"))


def test_find_broken_window_gap_of_seven_days_splits():
    abnormal = pd.to_datetime(["2026-03-27", "2026-04-03", "2026-05-08"])
    period = (D("2026-03-01"), D("2026-03-31"))
    assert find_broken_window(abnormal, period) == (D("2026-03-27"), D("2026-03-27"))


def test_find_broken_window_requires_hit():
    with pytest.raises(ValueError):
        find_broken_window(pd.to_datetime(["2025-01-01"]), (D("2026-02-01"), D("2026-04-30")))


def test_broken_window_json_roundtrip(tmp_path):
    path = tmp_path / "bw.json"
    save_broken_window((D("2026-02-18"), D("2026-04-03")), path, rule="test")
    assert load_broken_window(path) == (D("2026-02-18"), D("2026-04-03"))


def test_load_broken_window_falls_back_to_config(tmp_path):
    with pytest.warns(UserWarning):
        assert load_broken_window(tmp_path / "missing.json") == BROKEN_WINDOW


def test_clean_sales_adds_columns_only():
    days = pd.date_range("2026-01-01", periods=60)
    rows = [(d, f"{i:03d}{j}", "chanel", 10.0) for i, d in enumerate(days) for j in range(10)]
    raw = _raw(rows)
    raw = raw[raw["date"] != D("2026-01-31")]  # one missing day -> window
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)  # one duplicate row
    raw.loc[raw.index[1], "price_usd"] = 0.0
    clean, _, window = clean_sales(raw, search_period=(D("2026-01-01"), D("2026-12-31")))
    assert list(clean.columns[: raw.shape[1]]) == list(raw.columns)
    assert {"brand_clean", "valid_price", "in_broken_window", "is_isolated_abnormal_day"} <= set(
        clean.columns
    )
    assert clean["listing_id"].is_unique and len(clean) == len(raw) - 1
    assert window == (D("2026-01-31"), D("2026-01-31"))
    assert not clean["in_broken_window"].any()  # no rows on the missing day
    assert (~clean["valid_price"]).sum() == 1


has_data = any(RAW_DIR.glob("part-*.parquet"))


@pytest.mark.skipif(not has_data, reason="raw data not present in data/raw/")
def test_clean_sales_on_raw_data_matches_saved_window():
    from trr.io import load_raw

    raw = load_raw()
    clean, _, window = clean_sales(raw)
    assert len(clean) == raw["listing_id"].nunique() == 3_200_762
    assert window == load_broken_window()
    for col in raw.columns:  # raw columns unchanged for the kept rows
        assert clean[col].dtype == raw[col].dtype
