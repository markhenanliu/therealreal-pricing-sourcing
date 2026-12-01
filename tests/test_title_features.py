import numpy as np
import pandas as pd
import pytest

from trr.title_features import (
    MODELS,
    NA,
    build_title_features,
    extract_title_features,
    model_columns,
    normalize_title,
)

ROWS = [
    # title, category_1, category_2, brand_family
    ("Classic Medium Double Flap Bag", "women", "handbags", "chanel"),
    ("Matte Niloticus Crocodile Himalaya Birkin 30", "women", "handbags", "hermes"),
    ("LV Monogram Neverfull MM", "women", "handbags", "louis-vuitton"),
    ("Horsebit 1955 Shoulder Bag", "women", "handbags", "gucci"),
    ("Vintage Suede Mini Bag w/ Tags", "women", "handbags", "prada"),
    ("Rockstud Accents Patent Leather Pumps", "women", "shoes", "valentino"),
    ("Crystal Embellished Satin Slingback Pumps", "women", "shoes", "manolo-blahnik"),
    ("18K 2.00ctw Diamond Hoop Earrings", "jewelry", "earrings", "unbranded"),
    ("14K Sapphire & Diamond Cocktail Ring", "jewelry", "rings", "unbranded"),
    ("Platinum 4.04ct Lab-Grown Diamond Engagement Ring", "jewelry", "rings", "unbranded"),
    ("18K Vintage Alhambra Necklace", "jewelry", "necklaces", "van-cleef-arpels"),
    ("18K Diamond B.zero1 Ring", "jewelry", "rings", "bvlgari"),
    ("Faux Pearl CC Brooch 2023", "jewelry", "brooches", "chanel"),
]


@pytest.fixture
def frame():
    return pd.DataFrame(ROWS, columns=["title", "category_1", "category_2", "brand_family"])


@pytest.fixture
def feats(frame):
    return extract_title_features(frame)


def test_normalize_title():
    out = normalize_title(pd.Series(["Panthère de Cartier", "Re-Edition 2005", "1.90ctw", None]))
    assert out.tolist() == ["panthere de cartier", "re edition 2005", "1.90ctw", ""]


def test_models(feats):
    assert feats["model"].tolist() == [
        "chanel_classic_flap",
        "hermes_birkin",
        "lv_neverfull",
        "gucci_horsebit_1955",
        "other",
        "valentino_rockstud",
        "other",
        "other",
        "other",
        "other",
        "vca_alhambra",
        "bvlgari_b_zero1",
        "other",
    ]


def test_materials_only_for_bags_and_shoes(feats):
    assert feats["material"].tolist()[:7] == [
        "leather",  # nothing stated -> reference
        "exotic",
        "canvas",
        "leather",
        "suede",
        "patent",  # patent beats leather
        "textile",
    ]
    assert (feats["material"].iloc[7:] == NA).all()
    assert feats["is_exotic"].tolist()[:2] == [False, True]


def test_sizes_only_for_bags(feats):
    assert feats["size_word"].tolist()[:5] == ["medium", "none", "medium", "none", "mini"]
    assert (feats["size_word"].iloc[5:] == NA).all()


def test_jewelry_metal_carat_stone(feats):
    j = feats.iloc[7:]
    assert j["metal"].tolist() == [
        "gold_18k",
        "gold_14k",
        "platinum",
        "gold_18k",
        "gold_18k",
        "none",
    ]
    assert j["carat_weight"].tolist() == [2.0, 0.0, 4.04, 0.0, 0.0, 0.0]
    assert j["main_stone"].tolist() == [
        "diamond",
        "precious_color",  # sapphire is named before diamond
        "diamond",
        "none",
        "diamond",
        "costume",  # "faux" comes before "pearl"
    ]
    assert j["is_lab_grown"].tolist() == [False, False, True, False, False, False]
    assert (feats["metal"].iloc[:7] == NA).all()
    assert (feats["carat_weight"].iloc[:7] == 0).all()


def test_shoe_details(feats):
    assert feats["shoe_studded"].tolist()[5:7] == [True, False]
    assert feats["shoe_embellished"].tolist()[5:7] == [False, True]
    assert not feats["shoe_studded"].iloc[:5].any()


def test_flags_and_years(feats):
    assert feats["is_vintage"].tolist()[4] and feats["is_vintage"].tolist()[10]
    assert feats["has_tags"].tolist()[4] and feats["has_tags"].sum() == 1
    # "Horsebit 1955" is a model name, not a year.
    assert pd.isna(feats["year"].iloc[3])
    assert feats["year"].iloc[12] == 2023
    assert feats["year_bucket"].iloc[12] == "y2020_plus"
    assert feats["year_bucket"].iloc[0] == "none"


def test_model_columns_are_numeric_and_skip_references(feats):
    cols = model_columns(feats, min_count=1)
    assert all(c.startswith("tf_") for c in cols)
    assert "tf_material_leather" not in cols and "tf_model_other" not in cols
    assert "tf_metal_n/a" not in cols and "tf_material_n/a" not in cols
    assert cols["tf_material_exotic"].tolist()[:2] == [0, 1]
    assert np.isclose(cols["tf_log_carat"].iloc[7], np.log1p(2.0))
    assert cols.isna().sum().sum() == 0
    assert all(np.issubdtype(t, np.number) for t in cols.dtypes)


def test_rare_levels_fold_into_reference(feats):
    cols = model_columns(feats, min_count=2)
    assert "tf_model_hermes_birkin" not in cols  # only one row
    assert "tf_metal_gold_18k" in cols  # three rows


def test_build_table_one_row_per_listing():
    n = 25
    clean = pd.DataFrame(
        {
            "listing_id": [str(i) for i in range(n)],
            "brand_clean": ["chanel"] * 20 + ["unknown"] * 5,
            "listing_slug": [f"chanel-bag-{i:05d}" for i in range(n)],
            "title": ["Classic Medium Double Flap Bag"] * n,
            "category_1": ["women"] * n,
            "category_2": ["handbags"] * n,
        }
    )
    table = build_title_features(clean, min_count=1)
    assert len(table) == n and table["listing_id"].is_unique
    assert {"brand_recovered", "brand_source", "brand_family"} <= set(table.columns)
    assert "brand_clean" not in table.columns  # no clash when joined onto the clean table
    assert table["brand_recovered"].eq("chanel").all()
    assert table["tf_model_chanel_classic_flap"].eq(1).all()


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        extract_title_features(pd.DataFrame({"title": ["x"]}))


def test_exotic_prints_are_not_exotic_skins():
    df = pd.DataFrame(
        [
            ("Snakeskin Animal Print Pumps", "women", "shoes", "x"),
            ("Python-Embossed Leather Tote", "women", "handbags", "x"),
            ("Python Clutch", "women", "handbags", "x"),
        ],
        columns=["title", "category_1", "category_2", "brand_family"],
    )
    out = extract_title_features(df)
    assert out["material"].tolist() == ["exotic_look", "exotic_look", "exotic"]
    assert out["is_exotic"].tolist() == [False, False, True]


def _features(rows):
    df = pd.DataFrame(rows, columns=["title", "category_1", "category_2", "brand_family"])
    return extract_title_features(df)


def test_lace_up_is_a_closure_not_lace():
    out = _features(
        [
            ("Leather Lace-Up Boots", "women", "shoes", "x"),
            ("Lace Slingback Pumps", "women", "shoes", "x"),
        ]
    )
    assert out["material"].tolist() == ["leather", "textile"]


def test_monogram_with_a_leather_word_is_leather():
    out = _features(
        [
            ("LV Monogram Leather Loafers", "women", "shoes", "louis-vuitton"),
            ("Lambskin Monogram Sade Bag", "women", "handbags", "saint-laurent"),
            ("LV Monogram Neverfull MM", "women", "handbags", "louis-vuitton"),
            ("GG Canvas Monogram GG Leather Tote", "women", "handbags", "gucci"),
        ]
    )
    assert out["material"].tolist() == ["leather", "leather", "canvas", "canvas"]


def test_goyard_st_louis_with_a_full_stop():
    out = _features(
        [
            ("Goyardine St.Louis PM", "women", "handbags", "goyard"),
            ("Goyardine St. Louis GM", "women", "handbags", "goyard"),
            ("Saint Louis Tote", "women", "handbags", "goyard"),
        ]
    )
    assert (out["model"] == "goyard_st_louis").all()


def test_model_numbers_are_not_years():
    out = _features(
        [
            ("Re-Edition 2005 Shoulder Bag", "women", "handbags", "prada"),
            ("Re-Edition 1978 Mini Bag 2024", "women", "handbags", "prada"),
            ("Jackie 1961 Small Hobo", "women", "handbags", "gucci"),
            ("Tennis 1977 Sneakers", "women", "shoes", "gucci"),
            ("2014 Interlocking CC Logo Flap Bag", "women", "handbags", "chanel"),
        ]
    )
    assert pd.isna(out["year"].iloc[0])
    assert out["year"].iloc[1] == 2024
    assert out["year"].iloc[2:4].isna().all()
    assert out["year"].iloc[4] == 2014


def test_model_labels_are_unique_per_scope():
    # A label shared across scopes becomes one tf_ column, so a bag and a bracelet
    # would get the same price ratio.
    labels = [label for _, _, label, _ in MODELS]
    assert len(labels) == len(set(labels))


def test_hermes_kelly_bag_and_jewelry_are_separate():
    out = _features(
        [
            ("Togo Kelly 28", "women", "handbags", "hermes"),
            ("Kelly Double Tour Wrap Bracelet", "jewelry", "bracelets", "hermes"),
        ]
    )
    assert out["model"].tolist() == ["hermes_kelly", "hermes_kelly_jewelry"]
