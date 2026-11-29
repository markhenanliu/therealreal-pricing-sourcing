import numpy as np
import pandas as pd
import pytest

from trr.scorecard import (
    NO_SIGNAL,
    QUADRANT_ORDER,
    assign_quadrant,
    build_scorecard,
    category_log_change,
    category_log_change_excl_broken_window,
    dom_vs_category,
    join_inputs,
    price_signal,
    relative_to_category,
    robustness_summary,
    segment_gmv,
    select_sell_segments,
    top_by_quadrant,
)

CAT_CHANGE = {"bags": np.log(0.95), "shoes": np.log(1.02)}
# Category change refitted without the broken window: deliberately different from the
# full fit, so a test using the wrong baseline gets different vs-category values.
CAT_CHANGE_EXCL = {"bags": np.log(0.97), "shoes": np.log(1.00)}


def make_momentum(rows):
    """rows: (brand, category, vs_cat, excl_vs_cat, direction, available).

    ``excl_vs_cat`` is the broken-window refit relative to the category refitted the
    same way (``CAT_CHANGE_EXCL``), as notebook 05 defines it.
    """
    out = []
    for brand, cat, vs, excl, direction, avail in rows:
        c, c_excl = CAT_CHANGE[cat], CAT_CHANGE_EXCL[cat]
        out.append(
            {
                "brand_family": brand,
                "category_2": cat,
                "momentum": np.expm1(np.log1p(vs) + c),
                "momentum_vs_category": vs,
                "momentum_excl_broken_window": np.expm1(np.log1p(excl) + c_excl),
                "category_change_excl_broken_window": np.expm1(c_excl),
                "direction": direction,
                "momentum_available": avail,
                "sales_recent": 1,
            }
        )
    return pd.DataFrame(out)


def make_sell(rows, level="brand_category"):
    """rows: (brand, category, sales, median_dom[, share_sold_30d])."""
    return pd.DataFrame(
        [
            {
                "level": level,
                "brand_family": b,
                "category_2": c,
                "subcategory": None,
                "sales": s,
                "median_dom": r[3],
                "share_sold_30d": r[4] if len(r) > 4 else 0.3,
                "sales_recent": 2,
                "markdown_share": 0.2,
            }
            for r in rows
            for b, c, s in [r[:3]]
        ]
    )


@pytest.fixture
def inputs():
    momentum = make_momentum(
        [
            ("a", "bags", 0.10, 0.08, "outpacing", True),  # fast  -> aggressively
            ("b", "bags", 0.05, -0.01, "outpacing", True),  # slow  -> selectively; flips
            ("c", "bags", -0.10, -0.12, "lagging", True),  # at median -> slow -> deprioritize
            ("d", "shoes", -0.20, -0.18, "lagging", True),  # fast  -> volume play
            ("e", "shoes", 0.01, 0.02, "in_line", True),  # no signal
            ("f", "shoes", np.nan, np.nan, None, False),  # no signal (unavailable)
        ]
    )
    sell = make_sell(
        [
            ("a", "bags", 1000, 30, 0.5),
            ("b", "bags", 900, 50, 0.2),
            ("c", "bags", 800, 40, 0.3),  # tied on DOM and on share -> slow
            ("d", "shoes", 700, 40),
            ("e", "shoes", 600, 60),
            ("f", "shoes", 500, 55),
            ("g", "shoes", 499, 10),  # below the sales threshold
        ]
    )
    sell = pd.concat([sell, make_sell([("a", "bags", 5000, 1)], level="brand_subcategory")])
    return momentum, sell


def test_select_sell_segments_filters_level_and_sales(inputs):
    _, sell = inputs
    out = select_sell_segments(sell)
    assert sorted(out["brand_family"]) == list("abcdef")
    assert "level" not in out.columns


def test_join_inputs_one_to_one(inputs):
    momentum, sell = inputs
    joined, report = join_inputs(momentum, sell)
    assert report.is_one_to_one and report.n_matched == len(joined) == 6
    assert {"sales_recent", "sales_recent_momentum"} <= set(joined.columns)


def test_join_inputs_reports_mismatch(inputs):
    momentum, sell = inputs
    momentum = pd.concat([momentum, make_momentum([("z", "bags", 0.0, 0.0, "in_line", True)])])
    sell = sell[sell["brand_family"] != "a"]
    joined, report = join_inputs(momentum, sell)
    assert not report.is_one_to_one
    assert sorted(report.momentum_only["brand_family"]) == ["a", "z"]
    assert report.sell_only.empty and len(joined) == 5


def test_join_inputs_rejects_duplicate_keys(inputs):
    momentum, sell = inputs
    with pytest.raises(ValueError, match="duplicate"):
        join_inputs(pd.concat([momentum, momentum.iloc[:1]]), sell)


def test_category_log_change_recovers_and_validates(inputs):
    momentum, _ = inputs
    cc = category_log_change(momentum)
    assert cc["bags"] == pytest.approx(CAT_CHANGE["bags"])
    assert cc["shoes"] == pytest.approx(CAT_CHANGE["shoes"])
    bad = momentum.copy()
    bad.loc[0, "momentum"] += 0.05
    with pytest.raises(ValueError, match="not constant"):
        category_log_change(bad)


def test_relative_to_category_roundtrip(inputs):
    momentum, _ = inputs
    rel = relative_to_category(momentum["momentum"], momentum["category_2"], pd.Series(CAT_CHANGE))
    np.testing.assert_allclose(rel, momentum["momentum_vs_category"])


def test_dom_vs_category_strictly_below_is_fast():
    dom = pd.Series([30.0, 40.0, 50.0, 10.0, 20.0])
    cat = pd.Series(["x", "x", "x", "y", "y"])
    out = dom_vs_category(dom, cat)
    assert out["dom_category_median"].tolist() == [40, 40, 40, 15, 15]
    assert out["dom_vs_category"].tolist() == [-10, 0, 10, -5, 5]
    assert out["speed"].tolist() == ["fast", "slow", "slow", "fast", "slow"]
    assert out["at_category_median"].tolist() == [False, True, False, False, False]
    assert not out["speed_by_tiebreak"].any()


def test_dom_tie_broken_by_share_sold_30d():
    dom = pd.Series([30.0, 40.0, 50.0, 10.0, 20.0, 30.0])
    cat = pd.Series(["x", "x", "x", "y", "y", "y"])
    share = pd.Series([0.5, 0.6, 0.1, 0.5, 0.2, 0.4])  # medians: x 0.5, y 0.4
    out = dom_vs_category(dom, cat, share)
    assert out["at_category_median"].tolist() == [False, True, False, False, True, False]
    # x: tied segment sells more within 30 days than its category -> fast
    # y: tied segment sells less within 30 days than its category -> slow
    assert out["speed"].tolist() == ["fast", "fast", "slow", "fast", "slow", "slow"]
    assert out["speed_by_tiebreak"].tolist() == [False, True, False, False, True, False]
    assert out["share_30d_vs_category"].round(2).tolist() == [0.0, 0.1, -0.4, 0.1, -0.2, 0.0]


def test_dom_tie_with_equal_share_counts_as_slow():
    dom = pd.Series([30.0, 40.0, 50.0])
    cat = pd.Series(["x", "x", "x"])
    share = pd.Series([0.5, 0.3, 0.1])  # tied segment is also at the share median
    out = dom_vs_category(dom, cat, share)
    assert out["speed"].tolist() == ["fast", "slow", "slow"]


def test_price_signal_requires_available_and_not_in_line():
    direction = pd.Series(["outpacing", "lagging", "in_line", "outpacing", None])
    available = pd.Series([True, True, True, False, False])
    out = price_signal(direction, available)
    assert out.tolist()[:2] == ["outpacing", "lagging"]
    assert out.iloc[2:].isna().all()


def test_assign_quadrant_all_cells():
    signal = pd.Series(["outpacing", "outpacing", "lagging", "lagging", None, "lagging"])
    speed = pd.Series(["fast", "slow", "fast", "slow", "fast", None])
    out = assign_quadrant(signal, speed)
    assert out.tolist() == [*QUADRANT_ORDER[:4], NO_SIGNAL, NO_SIGNAL]
    assert list(out.cat.categories) == QUADRANT_ORDER


def test_build_scorecard_and_robustness(inputs):
    momentum, sell = inputs
    joined, _ = join_inputs(momentum, sell)
    sc = build_scorecard(joined).set_index("brand_family")
    assert sc.loc["a", "quadrant"] == "Source aggressively"
    assert sc.loc["b", "quadrant"] == "Source selectively"
    assert sc.loc["c", "quadrant"] == "Deprioritize" and sc.loc["c", "at_category_median"]
    assert sc.loc["d", "quadrant"] == "Volume play"
    assert sc.loc[["e", "f"], "quadrant"].eq(NO_SIGNAL).all()
    np.testing.assert_allclose(
        sc.loc[list("abcde"), "momentum_excl_vs_category"], [0.08, -0.01, -0.12, -0.18, 0.02]
    )
    # b flips sign without the broken window: outpacing+slow -> lagging+slow
    assert sc.loc["b", "quadrant_excl_broken_window"] == "Deprioritize"
    assert sc.loc[["e", "f"], "quadrant_excl_broken_window"].eq(NO_SIGNAL).all()

    rob = robustness_summary(sc.reset_index())
    assert rob["classified"] == 4 and rob["kept"] == 3
    assert rob["kept_share"] == pytest.approx(0.75)
    assert rob["kept_share_of_sales"] == pytest.approx((1000 + 800 + 700) / 3400)
    assert rob["moved"]["brand_family"].tolist() == ["b"]


def test_robustness_uses_excl_window_category_baseline(inputs):
    """The refit is read against the category refitted without the window, not the full fit."""
    momentum, sell = inputs
    joined, _ = join_inputs(momentum, sell)
    sc = build_scorecard(joined).set_index("brand_family")
    # Old (mixed-fit) method: subtract the full-fit category change instead.
    mixed = relative_to_category(
        sc["momentum_excl_broken_window"], sc["category_2"], category_log_change(sc.reset_index())
    )
    np.testing.assert_allclose(mixed["a"], np.expm1(np.log(1.08) + np.log(0.97 / 0.95)))
    assert not np.allclose(
        mixed.loc[list("abcde")], sc.loc[list("abcde"), "momentum_excl_vs_category"]
    )
    # b is +2.0% vs the full fit but -1.0% vs the refitted category: only the latter flips it.
    assert mixed["b"] > 0 and sc.loc["b", "momentum_excl_vs_category"] < 0


def test_category_log_change_excl_broken_window_reads_and_validates(inputs):
    momentum, _ = inputs
    cc = category_log_change_excl_broken_window(momentum)
    assert cc.to_dict() == pytest.approx(CAT_CHANGE_EXCL)
    with pytest.raises(KeyError, match="re-run notebook 05"):
        category_log_change_excl_broken_window(
            momentum.drop(columns="category_change_excl_broken_window")
        )
    bad = momentum.copy()
    bad.loc[0, "category_change_excl_broken_window"] += 0.01
    with pytest.raises(ValueError, match="not constant"):
        category_log_change_excl_broken_window(bad)


def test_segment_gmv():
    sales = pd.DataFrame(
        {
            "brand_family": ["a", "a", "b"],
            "category_2": ["bags", "bags", "shoes"],
            "price_usd": [100.0, 50.0, 20.0],
        }
    )
    out = segment_gmv(sales).set_index("brand_family")
    assert out.loc["a", "gmv"] == 150 and out.loc["a", "gmv_sales"] == 2
    assert out.loc["b", "gmv"] == 20


def test_top_by_quadrant(inputs):
    momentum, sell = inputs
    sc = build_scorecard(join_inputs(momentum, sell)[0])
    top = top_by_quadrant(sc, n=1)
    assert top["quadrant"].tolist() == QUADRANT_ORDER
    assert top.loc[top["quadrant"] == NO_SIGNAL, "brand_family"].item() == "e"
