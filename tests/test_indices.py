"""Tests for the Track B index fit (trr.indices), on synthetic data with known answers."""

import numpy as np
import pandas as pd
import pytest

from trr.indices import (
    BASE_MONTH,
    PRIOR_WINDOW,
    RECENT_WINDOW,
    SENSITIVITY_BASE_MONTH,
    category_month_effects,
    eligible_segments,
    fit_month_effects,
    hc1_month_se,
    month_range,
    run_segments,
    segment_design,
    segment_index_table,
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
