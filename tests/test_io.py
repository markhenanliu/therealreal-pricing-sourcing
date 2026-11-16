import pytest

from trr.config import RAW_DIR
from trr.io import load_raw

has_data = any(RAW_DIR.glob("part-*.parquet"))


@pytest.mark.skipif(not has_data, reason="raw data not present in data/raw/")
def test_load_raw_shape_and_columns():
    df = load_raw()
    assert df.shape == (3_235_839, 11)
    assert {"date", "listing_id", "title", "brand_slug", "price_usd"} <= set(df.columns)
    assert str(df["date"].dtype).startswith("datetime64")
    assert (df["units"] == 1).all()
