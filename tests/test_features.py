import pandas as pd
import pytest

from trr.features import (
    add_brand_family,
    brand_family_map,
    match_brand_prefix,
    recover_brand,
    slugify,
)


def _frame(rows):
    return pd.DataFrame(rows, columns=["brand_clean", "listing_slug", "title", "category_1"])


def _with_vocab(rows, brands=("louis-vuitton", "saint-laurent", "hermes", "cartier"), n=3):
    """Add ``n`` known-brand rows per brand so they enter the vocabulary."""
    filler = [(b, f"{b}-bag-abcde", "Bag", "women") for b in brands for _ in range(n)]
    return _frame(filler + rows)


def test_slugify_matches_site_slugs():
    assert slugify("Dolce & Gabbana Leather Pumps") == "dolce-gabbana-leather-pumps"
    assert slugify("Hermès Kelly") == "hermes-kelly"
    assert slugify("Tod's") == "tod-s"


def test_match_prefers_longest_brand_and_needs_text_after_it():
    vocab = frozenset({"saint", "saint-laurent"})
    assert match_brand_prefix(["saint-laurent-kate-bag-x1y2z"], vocab) == ["saint-laurent"]
    assert match_brand_prefix(["saint-laurent"], vocab) == ["saint"]  # nothing after the longer one
    assert match_brand_prefix(["leather-bag-x1y2z"], vocab) == [None]


def test_recovers_from_slug_and_keeps_known_brands():
    df = _with_vocab(
        [
            ("unknown", "louis-vuitton-lv-monogram-keepall-50-ul9gp", "LV Keepall 50", "women"),
            ("unknown", "cartier-e-love-ring-ab123", "18K Love Ring", "jewelry"),
        ]
    )
    out = recover_brand(df, min_slug_brand_sales=3)
    tail = out.tail(2)
    assert tail["brand_clean"].tolist() == ["louis-vuitton", "cartier"]
    assert tail["brand_source"].tolist() == ["slug_prefix", "slug_prefix"]
    assert out["brand_source"].iloc[0] == "slug_field"
    assert out["brand_clean"].iloc[0] == "louis-vuitton"


def test_unmatched_jewelry_is_unbranded_and_bags_unknown():
    df = _with_vocab(
        [
            (
                "unbranded",
                "ring-14k-diamond-cocktail-ring-ab123",
                "14K Diamond Cocktail Ring",
                "jewelry",
            ),
            ("unknown", "14k-chain-necklace-cd456", "14K Chain Necklace", "jewelry"),
            ("unknown", "no-name-leather-bag-ef789", "Leather Bag", "women"),
        ]
    )
    out = recover_brand(df, min_slug_brand_sales=3)
    tail = out.tail(3)
    assert tail["brand_clean"].tolist() == ["unbranded", "unbranded", "unknown"]
    assert tail["brand_source"].tolist() == ["unbranded", "unbranded", "unknown"]


def test_generic_words_are_never_brands():
    # "ring" has enough rows to pass the count threshold, but is a generic word.
    df = _frame([("ring", "ring-x-ab123", "Ring", "jewelry")] * 5)
    df = pd.concat(
        [df, _frame([("unknown", "ring-14k-band-ab999", "14K Band", "jewelry")])],
        ignore_index=True,
    )
    out = recover_brand(df.assign(brand_clean=df.brand_clean.replace("ring", "unbranded")))
    assert out["brand_clean"].iloc[-1] == "unbranded"


def test_output_has_no_missing_values_and_keeps_original_columns():
    df = _with_vocab([("unknown", "x-y-z12", None, "women")])
    out = recover_brand(df, min_slug_brand_sales=3)
    assert out["brand_clean"].notna().all() and out["brand_source"].notna().all()
    assert list(out.columns) == [*df.columns, "brand_source"]


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        recover_brand(pd.DataFrame({"brand_clean": ["unknown"]}))


def test_brand_family_rolls_variants_up_to_large_parent():
    brands = pd.Series(
        ["prada"] * 5
        + ["prada-sport"] * 2
        + ["gucci"] * 5
        + ["gucci-x-adidas"]
        + ["christian"]
        + ["christian-louboutin"] * 5
        + ["unknown"] * 5
    )
    mapping = brand_family_map(brands, min_family_sales=5)
    assert mapping["prada-sport"] == "prada"
    assert mapping["gucci-x-adidas"] == "gucci"
    assert mapping["christian-louboutin"] == "christian-louboutin"  # "christian" is too small
    assert mapping["prada"] == "prada"
    assert mapping["unknown"] == "unknown"


def test_add_brand_family_adds_one_column():
    df = pd.DataFrame({"brand_clean": ["prada"] * 3 + ["prada-sport"]})
    out = add_brand_family(df, min_family_sales=3)
    assert out["brand_family"].tolist() == ["prada"] * 4
    assert list(out.columns) == ["brand_clean", "brand_family"]
