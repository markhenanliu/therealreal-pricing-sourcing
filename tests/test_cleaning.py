"""Tests for trr.cleaning on small synthetic tables (no real data needed),
plus one end-to-end check that runs only when data/raw/ is present."""

import numpy as np
import pandas as pd
import pytest

from trr.cleaning import (
    add_brand_clean,
    add_window_flags,
    clean_brand,
    clean_sales,
    daily_counts,
    dedupe_listings,
    detect_broken_window,
    drop_invalid_rows,
    flag_abnormal_days,
    load_broken_window,
    save_broken_window,
    surrounding_median,
    window_span,
)
from trr.config import BROKEN_WINDOW, RAW_DIR

D = pd.Timestamp
PERIOD = (D("2026-02-01"), D("2026-04-30"))


def _raw(rows):
    """Small raw-like frame from (date, listing_id, brand_slug, price_usd) tuples."""
    df = pd.DataFrame(rows, columns=["date", "listing_id", "brand_slug", "price_usd"])
    df["date"] = pd.to_datetime(df["date"])
    df["title"] = "Bag"
    return df


def _daily_table(counts_by_day: dict, start="2026-01-01", n_days=150, base=10):
    """Raw-like table with `base` rows per day, overridden by counts_by_day."""
    rows = []
    for i, day in enumerate(pd.date_range(start, periods=n_days)):
        n = counts_by_day.get(str(day.date()), base)
        rows += [(day, f"{i:04d}{j:04d}", "chanel", 100.0) for j in range(n)]
    return _raw(rows)


# --------------------------------------------------------------------------- rows


def test_dedupe_keeps_first_occurrence_and_columns():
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
    assert list(out["listing_id"]) == ["99", "100"]  # sorted by date, then numeric id


def test_drop_invalid_rows():
    raw = _raw(
        [
            ("2026-01-01", "1", "a", 10.0),
            ("2026-01-01", "2", "a", np.nan),
            ("2026-01-01", "3", "a", 0.0),
            ("2026-01-01", "4", "a", 5.0),
        ]
    )
    raw.loc[3, "title"] = None
    out = drop_invalid_rows(raw)
    assert out["listing_id"].tolist() == ["1"]
    assert list(out.columns) == list(raw.columns)


def test_brand_clean_matches_track_b_rule():
    s = pd.Series([None, "  ", "Ring", "earrings", " Chanel ", "louis-vuitton", np.nan])
    assert clean_brand(s).tolist() == [
        "unknown",
        "unknown",
        "unbranded",
        "unbranded",
        "chanel",
        "louis-vuitton",
        "unknown",
    ]
    raw = _raw([("2026-01-01", "1", "ring", 1.0)])
    out = add_brand_clean(raw)
    assert out["brand_slug"].tolist() == ["ring"]  # unchanged
    assert out["brand_clean"].tolist() == ["unbranded"]


# --------------------------------------------------------------------------- days


def test_daily_counts_fills_missing_days():
    raw = _raw([("2026-01-01", "1", "a", 1.0), ("2026-01-03", "2", "a", 1.0)])
    assert daily_counts(raw).tolist() == [1, 0, 1]


def test_surrounding_median_excludes_the_day_and_missing_days():
    counts = pd.Series([10] * 40, index=pd.date_range("2026-01-01", periods=40))
    counts.iloc[20] = 1000  # the day itself must not move its own reference
    counts.iloc[10] = 0  # missing days are ignored, not treated as 0
    med = surrounding_median(counts)
    assert med.iloc[20] == 10
    assert med.iloc[10] == 10


def test_flag_abnormal_days_rule():
    counts = pd.Series(100, index=pd.date_range("2026-01-01", periods=60))
    counts.iloc[30] = 0  # missing
    counts.iloc[31] = 201  # > 200%
    counts.iloc[32] = 49  # < 50%
    counts.iloc[33] = 200  # exactly 200%: not abnormal
    counts.iloc[34] = 50  # exactly 50%: not abnormal
    flags = flag_abnormal_days(counts)
    assert flags["is_abnormal"].iloc[30:35].tolist() == [True, True, True, False, False]
    assert flags["is_abnormal"].sum() == 3


def test_window_span_merges_days_fewer_than_7_apart():
    days = pd.to_datetime(
        ["2026-01-05", "2026-01-29", "2026-02-02", "2026-02-20", "2026-02-26", "2026-05-03"]
    )
    # 29 Jan joins 2 Feb (4 days apart); 20 and 26 Feb are 6 apart -> merged;
    # 5 Jan and 3 May are far away. The window covers every cluster touching Feb-Apr.
    assert window_span(days, PERIOD) == (D("2026-01-29"), D("2026-02-26"))


def test_window_span_gap_of_exactly_7_days_splits():
    days = pd.to_datetime(["2026-04-23", "2026-04-30", "2026-05-07"])
    # 23 & 30 Apr: 7 apart -> separate clusters, both inside the period;
    # 7 May is 7 days after 30 Apr -> separate and outside -> not included.
    assert window_span(days, PERIOD) == (D("2026-04-23"), D("2026-04-30"))


def test_window_span_requires_abnormal_day_in_period():
    with pytest.raises(ValueError):
        window_span(pd.to_datetime(["2025-01-01"]), PERIOD)


def test_detect_broken_window_and_flags():
    outage = {f"2026-03-{d:02d}": 0 for d in range(10, 16)}  # 10-15 Mar missing
    outage["2026-03-16"] = 60  # backfill spike
    outage["2026-01-20"] = 40  # isolated spike outside the period
    raw = _daily_table(outage)
    window = detect_broken_window(raw, PERIOD)
    assert (window.start, window.end) == (D("2026-03-10"), D("2026-03-16"))
    assert window.isolated_days == [D("2026-01-20")]

    flagged = add_window_flags(raw, window)
    assert flagged["in_broken_window"].sum() == 60
    assert flagged["is_isolated_abnormal_day"].sum() == 40
    assert not (flagged["in_broken_window"] & flagged["is_isolated_abnormal_day"]).any()


def test_clean_sales_keeps_raw_columns_and_dtypes():
    raw = _daily_table({"2026-03-12": 0, "2026-03-13": 0})
    raw["units"] = np.int32(1)
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)  # one duplicate
    raw.loc[5, "price_usd"] = 0.0  # one invalid row
    clean, window, steps = clean_sales(raw, PERIOD)
    assert list(clean.columns) == list(raw.columns) + [
        "brand_clean",
        "in_broken_window",
        "is_isolated_abnormal_day",
    ]
    assert all(clean[c].dtype == raw[c].dtype for c in raw.columns)
    assert len(clean) == len(raw) - 2
    assert (window.start, window.end) == (D("2026-03-12"), D("2026-03-13"))
    rows = steps.set_index("step")["rows"]
    assert rows["Clean rows"] == len(clean)
    assert rows["Duplicate listing_id (later occurrences)"] == 1


def test_clean_sales_drops_invalid_rows_before_dedupe():
    # Listing "1" is first seen without a price; its later valid record must survive.
    raw = _daily_table({"2026-02-01": 0}, n_days=60)  # one missing day so a window exists
    extra = _raw(
        [
            ("2026-01-10", "1", "chanel", np.nan),
            ("2026-01-12", "1", "chanel", 900.0),
        ]
    )
    raw = pd.concat([raw, extra], ignore_index=True)
    clean, _, steps = clean_sales(raw, (D("2026-01-01"), D("2026-03-01")))
    kept = clean.loc[clean["listing_id"] == "1"]
    assert len(kept) == 1
    assert kept["date"].iloc[0] == D("2026-01-12") and kept["price_usd"].iloc[0] == 900.0
    rows = steps.set_index("step")["rows"]
    assert rows["Price missing"] == 1
    assert rows["Duplicate listing_id (later occurrences)"] == 0


# --------------------------------------------------------------------------- JSON


def test_broken_window_json_roundtrip(tmp_path):
    raw = _daily_table({"2026-03-12": 0})
    window = detect_broken_window(raw, PERIOD)
    path = tmp_path / "broken_window.json"
    save_broken_window(window, path)
    assert load_broken_window(path) == (D("2026-03-12"), D("2026-03-12"))


def test_load_broken_window_falls_back_to_config(tmp_path):
    with pytest.warns(UserWarning):
        assert load_broken_window(tmp_path / "missing.json") == BROKEN_WINDOW


# --------------------------------------------------------------------------- real data

has_data = any(RAW_DIR.glob("part-*.parquet"))


@pytest.mark.skipif(not has_data, reason="raw data not present in data/raw/")
def test_clean_sales_on_raw_data():
    from trr.io import load_raw

    raw = load_raw()
    clean, window, _ = clean_sales(raw)
    assert clean["listing_id"].is_unique
    assert (clean["price_usd"] > 0).all() and clean["title"].notna().all()
    assert all(clean[c].dtype == raw[c].dtype for c in raw.columns)
    assert PERIOD[0] <= window.start <= window.end <= D("2026-05-31")
    # config.BROKEN_WINDOW (the fallback when the JSON is missing) matches the detected window
    assert (window.start, window.end) == BROKEN_WINDOW
