"""Tests for the Track B index fit (trr.indices), on synthetic data with known answers."""

import numpy as np
import pandas as pd
import pytest

from trr.indices import (
    BASE_MONTH,
    BROKEN_WINDOW_MONTHS,
    MIN_MONTH_SALES,
    MIN_WINDOW_SALES,
    PRIOR_WINDOW,
    RECENT_WINDOW,
    SENSITIVITY_BASE_MONTH,
    THIN_MONTH_SALES,
    category_change_excl_broken_window,
    category_month_effects,
    eligible_segments,
    fit_month_effects,
    hc1_month_se,
    month_range,
    run_segments,
    segment_design,
    segment_index_table,
    segment_momentum,
    window_change,
)

MONTHS = month_range("2025-02", "2026-10")
# Known log month effects relative to March 2025: +1% a month, plus a +5% step from Apr 2026.
TRUE_EFFECT = {m: 0.01 * (i - 1) + (0.05 if m >= "2026-04" else 0.0) for i, m in enumerate(MONTHS)}


def make_segment_data(
    n_per_month: int = 60,
    noise: float = 0.0,
    brands=("chanel",),
    shift: dict | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Rows shaped like notebook 05's joined table, with known effects."""
    rng = np.random.default_rng(seed)
    rows = []
    for brand in brands:
        brand_shift = (shift or {}).get(brand, 0.0)
        for m in MONTHS:
            for i in range(n_per_month):
                sub = "totes" if i % 3 else "shoulder-bags"
                exotic = int(i % 5 == 0)
                log_p = (
                    np.log(1000)
                    + TRUE_EFFECT[m]
                    + (brand_shift if m >= "2026-04" else 0.0)
                    + (0.2 if sub == "shoulder-bags" else 0.0)
                    + 0.7 * exotic
                    + noise * rng.standard_normal()
                )
                rows.append(
                    {
                        "brand_family": brand,
                        "category_2": "handbags",
                        "month": m,
                        "subcat_key": sub,
                        "tf_material_exotic": exotic,
                        "tf_duplicate_of_exotic": exotic,  # collinear on purpose
                        "log_price": log_p,
                        "price_usd": float(np.exp(log_p)),
                        "in_broken_window": m in ("2026-02", "2026-03") and i % 2 == 0,
                    }
                )
    return pd.DataFrame(rows)


FEATURES = ["tf_material_exotic", "tf_duplicate_of_exotic"]


def test_design_drops_collinear_columns_and_keeps_months():
    design = segment_design(make_segment_data(), FEATURES)
    assert design.ref_month == BASE_MONTH
    assert design.n_dropped_collinear == 1
    assert sum(n.startswith("month_") for n in design.names) == len(MONTHS) - 1


def test_month_effects_recovered_and_base_is_100():
    seg = make_segment_data()
    design = segment_design(seg, FEATURES)
    point, boot = fit_month_effects(design, n_boot=20, seed=1)
    expected = np.array([TRUE_EFFECT[m] for m in design.months])
    assert np.allclose(point, expected, atol=1e-8)
    table = segment_index_table(seg, design, point, boot, MONTHS)
    base = table.set_index("month").loc[BASE_MONTH]
    assert base["index"] == pytest.approx(100)
    assert base["lower"] == pytest.approx(100) and base["upper"] == pytest.approx(100)


def test_july_rebase_is_consistent():
    seg = make_segment_data(noise=0.1)
    design = segment_design(seg, FEATURES)
    point, boot = fit_month_effects(design, n_boot=30, seed=2)
    t = segment_index_table(seg, design, point, boot, MONTHS).set_index("month")
    rebased = 100 * t["index"] / t.loc[SENSITIVITY_BASE_MONTH, "index"]
    assert np.allclose(rebased, t["index_jul2025"])
    assert t.loc[SENSITIVITY_BASE_MONTH, "index_jul2025"] == pytest.approx(100)


def test_bands_are_ordered_and_cover_truth():
    seg = make_segment_data(noise=0.15, seed=3)
    design = segment_design(seg, FEATURES)
    point, boot = fit_month_effects(design, n_boot=100, seed=3)
    t = segment_index_table(seg, design, point, boot, MONTHS).set_index("month")
    est = t.dropna(subset=["index"])
    assert (est["lower"] <= est["index"] + 1e-9).all()
    assert (est["index"] <= est["upper"] + 1e-9).all()
    truth = 100 * np.exp(pd.Series(TRUE_EFFECT))
    covered = ((est["lower"] <= truth[est.index]) & (truth[est.index] <= est["upper"])).mean()
    assert covered >= 0.8


def test_bootstrap_and_hc1_agree_roughly():
    seg = make_segment_data(n_per_month=150, noise=0.2, seed=4)
    design = segment_design(seg, FEATURES)
    _, boot = fit_month_effects(design, n_boot=200, seed=4)
    se_hc1 = hc1_month_se(design).to_numpy()
    est = se_hc1 > 0  # the reference month has no standard error
    ratio = np.median(np.nanstd(boot, axis=0)[est] / se_hc1[est])
    assert 0.8 < ratio < 1.25


def test_thin_month_is_not_estimated_and_flagged():
    seg = make_segment_data()
    drop = seg.index[(seg["month"] == "2025-06")][5:]  # keep 5 sales in June 2025
    seg = seg.drop(drop)
    design = segment_design(seg, FEATURES)
    assert "2025-06" not in design.months
    point, boot = fit_month_effects(design, n_boot=10)
    t = segment_index_table(seg, design, point, boot, MONTHS).set_index("month")
    assert t.loc["2025-06", "quality_flag"] == "unavailable"
    assert t.loc["2025-06", "sales"] == 5
    assert t.loc["2025-02", "quality_flag"] == "partial"
    assert t.index.is_unique


def test_broken_window_months_are_flagged():
    assert BROKEN_WINDOW_MONTHS == ("2026-02", "2026-03", "2026-04")
    seg = make_segment_data()
    # Thin April 2026 (inside the window) and thin June 2026 (outside it).
    for month in ("2026-04", "2026-06"):
        rows = seg.index[seg["month"] == month]
        seg = seg.drop(rows[THIN_MONTH_SALES - 10 :])
    design = segment_design(seg, FEATURES)
    point, boot = fit_month_effects(design, n_boot=10)
    flag = segment_index_table(seg, design, point, boot, MONTHS).set_index("month")["quality_flag"]
    assert (flag[list(BROKEN_WINDOW_MONTHS)] == "broken_window").all()  # April too, though thin
    assert flag["2026-06"] == "thin"
    assert flag["2026-01"] == "ok" and flag["2026-05"] == "ok"
    assert flag["2025-02"] == "partial"


def test_window_change_recovers_known_momentum():
    effects = pd.Series(TRUE_EFFECT)
    change = window_change(effects.to_numpy(), list(effects.index))
    # +1%/month over a 6-month gap (=0.06) plus the +5% step in the recent window.
    assert change == pytest.approx(0.06 + 0.05)
    gap = effects.drop(PRIOR_WINDOW[0])
    assert np.isnan(window_change(gap.to_numpy(), list(gap.index)))


def test_vs_category_cancels_shared_shift():
    # Two brands share the month pattern; chanel gets an extra +10% in the recent window.
    data = make_segment_data(n_per_month=40, brands=("chanel", "coach"), shift={"chanel": 0.10})
    cat = category_month_effects(data, FEATURES, min_brand_sales=10)
    cat_change = window_change(cat.to_numpy(), list(cat.index))
    segments = eligible_segments(data, min_sales=10)
    _, momentum, diag = run_segments(
        data, segments, FEATURES, {"handbags": cat_change}, n_boot=20, progress_every=0
    )
    m = momentum.set_index("brand_family")
    assert (diag["status"] == "ok").all()
    # Raw momentum includes the shared shift (0.11); vs-category isolates chanel's +10%.
    assert np.log1p(m.loc["coach", "momentum"]) == pytest.approx(0.11, abs=1e-6)
    gap = np.log1p(m.loc["chanel", "momentum_vs_category"]) - np.log1p(
        m.loc["coach", "momentum_vs_category"]
    )
    assert gap == pytest.approx(0.10, abs=1e-6)
    assert m["momentum_available"].all()
    assert set(m["direction"]) <= {"outpacing", "lagging", "in_line"}


def test_run_segments_output_contract():
    data = make_segment_data(n_per_month=40, noise=0.1, brands=("chanel", "coach"))
    segments = eligible_segments(data, min_sales=10)
    index, momentum, _ = run_segments(
        data, segments, FEATURES, {"handbags": 0.0}, n_boot=10, progress_every=0
    )
    assert not index.duplicated(["brand_family", "category_2", "month"]).any()
    assert len(index) == 2 * len(MONTHS)
    for col in (
        "index",
        "lower",
        "upper",
        "index_jul2025",
        "naive_median_index",
        "sales",
        "quality_flag",
    ):
        assert col in index.columns
    assert not momentum.duplicated(["brand_family", "category_2"]).any()
    for col in (
        "momentum",
        "momentum_vs_category",
        "direction",
        "momentum_available",
        "momentum_excl_broken_window",
    ):
        assert col in momentum.columns
    assert momentum["recent_window"].iloc[0] == f"{RECENT_WINDOW[0]}..{RECENT_WINDOW[-1]}"


def test_window_change_partial_windows_for_sensitivity():
    effects = pd.Series(TRUE_EFFECT).drop("2026-03")
    months = list(effects.index)
    assert np.isnan(window_change(effects.to_numpy(), months))
    partial = window_change(effects.to_numpy(), months, require_all=False)
    prior = [TRUE_EFFECT[m] for m in PRIOR_WINDOW if m != "2026-03"]
    recent = [TRUE_EFFECT[m] for m in RECENT_WINDOW]
    assert partial == pytest.approx(np.mean(recent) - np.mean(prior))


def test_broken_window_sensitivity_is_filled():
    data = make_segment_data(n_per_month=40, brands=("chanel",))
    data.loc[data["month"].eq("2026-03"), "in_broken_window"] = True  # whole month, as in the data
    index, momentum, _ = run_segments(
        data,
        eligible_segments(data, min_sales=10),
        FEATURES,
        {"handbags": 0.0},
        n_boot=5,
        progress_every=0,
    )
    assert np.isfinite(momentum["momentum_excl_broken_window"]).all()


def test_excl_window_momentum_reads_against_a_refitted_category():
    # One brand, so the segment *is* its category: read on the same basis, the gap is 0.
    data = make_segment_data(n_per_month=40, brands=("coach",))
    data.loc[data["month"].eq("2026-03"), "in_broken_window"] = True  # whole month, as in the data
    _, momentum, _ = run_segments(
        data,
        eligible_segments(data, min_sales=10),
        FEATURES,
        {"handbags": 0.0},
        n_boot=5,
        progress_every=0,
    )
    seg_excl = np.log1p(momentum["momentum_excl_broken_window"].iloc[0])

    # The category fit uses sklearn's sparse solver, accurate to about 1e-7 here.
    cat_excl = category_change_excl_broken_window(data, FEATURES, min_brand_sales=10)
    prior = [TRUE_EFFECT[m] for m in PRIOR_WINDOW if m != "2026-03"]
    recent = [TRUE_EFFECT[m] for m in RECENT_WINDOW]
    assert cat_excl == pytest.approx(np.mean(recent) - np.mean(prior), abs=1e-5)
    assert seg_excl - cat_excl == pytest.approx(0.0, abs=1e-5)

    # The full-fit category change still averages March 2026 (+12%, the highest prior month),
    # so subtracting it leaves a spurious +0.5 point gap: the prior mean is 0.095 with March
    # and 0.090 without it.
    full = category_month_effects(data, FEATURES, min_brand_sales=10)
    cat_full = window_change(full.to_numpy(), list(full.index))
    assert seg_excl - cat_full == pytest.approx(0.005, abs=1e-5)


# --- Direction rule and momentum_available (they drive the 114 / 162 / 215 / 5 split) ---

BAND_HALF_WIDTH = 0.019  # 2.5th and 97.5th percentiles of linspace(-0.02, 0.02, 201)


def known_effects(design, recent_shift: float) -> tuple[np.ndarray, np.ndarray]:
    """Month effects with a known window change and bootstrap band.

    Point: 0 in every month except ``recent_shift`` in the recent window, so the window
    change is exactly ``recent_shift``. Replicates add an offset from -0.02 to +0.02 to
    the recent months, so the 95% band is ``recent_shift`` ± ``BAND_HALF_WIDTH``.
    """
    recent = np.isin(design.months, RECENT_WINDOW).astype(float)
    point = recent_shift * recent
    offsets = np.linspace(-0.02, 0.02, 201)[:, None]
    return point, point + offsets * recent


@pytest.mark.parametrize(
    "shift, category_change, expected",
    [
        (0.10, 0.00, "outpacing"),  # band 0.081..0.119 vs category, above 0
        (-0.10, 0.00, "lagging"),  # band -0.119..-0.081, below 0
        (0.01, 0.00, "in_line"),  # band -0.009..0.029 includes 0
        (0.10, 0.10, "in_line"),  # moves with its category
        (0.05, 0.10, "lagging"),  # rises, but less than its category
        (-0.03, -0.08, "outpacing"),  # falls, but less than its category (Louis Vuitton bags)
    ],
)
def test_direction_reads_the_band_against_the_category(shift, category_change, expected):
    seg = make_segment_data(n_per_month=40)
    design = segment_design(seg, FEATURES)
    point, boot = known_effects(design, shift)
    m = segment_momentum(seg, design, point, boot, category_change)
    assert m["momentum_available"] is True
    assert m["direction"] == expected
    rel = shift - category_change
    assert np.log1p(m["momentum_vs_category"]) == pytest.approx(rel)
    assert np.log1p(m["vs_category_lower"]) == pytest.approx(rel - BAND_HALF_WIDTH)
    assert np.log1p(m["vs_category_upper"]) == pytest.approx(rel + BAND_HALF_WIDTH)


@pytest.mark.parametrize("n_per_month, available", [(16, False), (17, True)])
def test_momentum_needs_enough_sales_in_each_window(n_per_month, available):
    # Six months per window: 16 a month is 96 sales, 17 a month is 102.
    assert 6 * 16 < MIN_WINDOW_SALES <= 6 * 17
    seg = make_segment_data(n_per_month=n_per_month)
    design = segment_design(seg, FEATURES)
    point, boot = known_effects(design, 0.10)  # a clear signal if the segment qualifies
    m = segment_momentum(seg, design, point, boot, 0.0)
    assert m["momentum_available"] is available
    assert m["direction"] == ("outpacing" if available else None)


@pytest.mark.parametrize("kept, available", [(MIN_MONTH_SALES - 1, False), (MIN_MONTH_SALES, True)])
def test_momentum_needs_every_window_month(kept, available):
    seg = make_segment_data(n_per_month=40)
    thin = seg.index[seg["month"].eq(RECENT_WINDOW[2])]
    seg = seg.drop(thin[kept:])  # one recent-window month keeps only `kept` sales
    design = segment_design(seg, FEATURES)
    point, boot = known_effects(design, 0.10)
    m = segment_momentum(seg, design, point, boot, 0.0)
    assert m["momentum_available"] is available
    assert m["direction"] == ("outpacing" if available else None)
