"""Track A: brand recovery and title features (notebook 03).

Brand recovery
--------------
``brand_slug`` is parsed from the listing URL, but it is missing for 6.5% of clean
rows. The URL slug itself (``listing_slug`` = brand + original title + 5-character
code) usually still starts with the brand, even when the title was edited later:
``louis-vuitton-lv-monogram-keepall-50-ul9gp`` → ``louis-vuitton``.

``recover_brand`` fills ``brand_clean`` in this order (recorded in ``brand_source``):

1. ``slug_field``: a real brand already in ``brand_clean``; left unchanged.
2. ``slug_prefix``: the longest known brand that the listing slug starts with.
   On rows whose brand we know, this rule returns the right brand 99.1% of the
   time and the right brand family 99.95% of the time.
3. Otherwise ``unbranded`` for jewelry (unbranded fine jewelry such as "14K Diamond
   Hoop Earrings") and ``unknown`` for handbags and shoes.

"Known brands" are the named ``brand_clean`` values with at least 20 sales, so
recovery never invents a brand that doesn't appear elsewhere. Matching brand names
at the start of titles was tested and dropped: it recovered 18 rows and produced
false matches such as "On" and "Frame".

Brand family
------------
``brand_clean`` holds 965 variants of large brands (sub-lines such as ``prada-sport``,
collaborations such as ``gucci-x-adidas``, and parsing debris such as
``gucci-horsebit-accent``), covering about 40k rows. ``brand_family`` maps each brand
to the shortest leading part of its slug that is itself a brand with at least 1,000
sales (``prada-sport`` → ``prada``), so brand-level indices and the scorecard don't
split one brand into several. Brands with no such parent are their own family.

Known limits
------------
- Collaborations go to the first-named brand: ``new-balance-x-miu-miu`` → ``new-balance``.
- ``yves-saint-laurent`` and ``saint-laurent`` (the house's old and new names) stay
  separate families, because neither slug starts with the other.
- Slug recovery picks the longest matching brand, so a listing slug that starts with
  a parsing variant (``gucci-horsebit-accent-…``) gets that variant as ``brand_clean``;
  ``brand_family`` then maps it back to ``gucci``.

Run these on the full clean table, not a sample: vocabularies and families depend on
brand sales counts. Notebook 03 saves the result to
``data/processed/title_features.parquet`` for other tracks to join on ``listing_id``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

import pandas as pd

from trr.config import GENERIC_BRAND_SLUGS

NOT_A_BRAND = frozenset({"unknown", "unbranded"})

# Minimum sales for a brand to be used when matching slugs.
MIN_SLUG_BRAND_SALES = 20
# Minimum sales for a brand to act as a family parent.
MIN_FAMILY_SALES = 1000

# Longest brand slug in the data has fewer tokens than this.
MAX_BRAND_TOKENS = 6

BRAND_SOURCES = ("slug_field", "slug_prefix", "unbranded", "unknown")


def slugify(text: str) -> str:
    """Lowercase, strip accents, and join alphanumeric runs with hyphens.

    Mirrors the site's URL slugs: "Dolce & Gabbana Leather Pumps" ->
    "dolce-gabbana-leather-pumps"; "Hermès" -> "hermes"; "Tod's" -> "tod-s".
    """
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def brand_vocabulary(brand_clean: pd.Series, min_sales: int) -> frozenset[str]:
    """Named brands with at least ``min_sales`` rows (generic words excluded)."""
    counts = brand_clean[~brand_clean.isin(NOT_A_BRAND | GENERIC_BRAND_SLUGS)].value_counts()
    return frozenset(counts[counts >= min_sales].index)


def match_brand_prefix(slugs: Iterable[str], vocab: frozenset[str]) -> list[str | None]:
    """Longest brand in ``vocab`` that each slug starts with (followed by ``-``).

    The brand must be followed by more text, so a bare brand slug with nothing
    after it still counts ("rebecca-minkoff-orz4k" -> "rebecca-minkoff").
    """
    out: list[str | None] = []
    for slug in slugs:
        tokens = str(slug).split("-")
        found = None
        # Leave at least one token after the brand.
        for k in range(min(MAX_BRAND_TOKENS, len(tokens) - 1), 0, -1):
            candidate = "-".join(tokens[:k])
            if candidate in vocab:
                found = candidate
                break
        out.append(found)
    return out


def recover_brand(
    df: pd.DataFrame, min_slug_brand_sales: int = MIN_SLUG_BRAND_SALES
) -> pd.DataFrame:
    """Return a copy with ``brand_clean`` filled where possible and ``brand_source`` added.

    Needs ``brand_clean`` (as built in notebook 02), ``listing_slug`` and ``category_1``.
    ``brand_slug`` is left untouched, so the original value is kept.
    """
    missing = {"brand_clean", "listing_slug", "category_1"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    brand = out["brand_clean"].astype(str)
    source = pd.Series("slug_field", index=out.index, dtype=object)
    todo = brand.isin(NOT_A_BRAND)

    vocab = brand_vocabulary(brand, min_slug_brand_sales)
    found = pd.Series(
        match_brand_prefix(out.loc[todo, "listing_slug"], vocab),
        index=out.index[todo],
        dtype=object,
    )
    hit = found.index[found.notna()]
    brand.loc[hit] = found[hit]
    source.loc[hit] = "slug_prefix"

    todo = todo & source.eq("slug_field")  # still unresolved
    is_jewelry = out["category_1"].eq("jewelry")
    for mask, label in [(todo & is_jewelry, "unbranded"), (todo & ~is_jewelry, "unknown")]:
        brand.loc[mask] = label
        source.loc[mask] = label

    out["brand_clean"] = brand
    out["brand_source"] = source
    return out


def brand_family_map(
    brand_clean: pd.Series, min_family_sales: int = MIN_FAMILY_SALES
) -> dict[str, str]:
    """Map each brand to its family: the shortest leading slug part with enough sales.

    ``prada-sport`` -> ``prada``; ``gucci-x-adidas`` -> ``gucci``;
    ``christian-louboutin`` stays itself because ``christian`` is not a large brand.
    """
    counts = brand_clean.value_counts()
    parents = set(counts[counts >= min_family_sales].index) - NOT_A_BRAND
    mapping: dict[str, str] = {}
    for brand in counts.index:
        tokens = str(brand).split("-")
        mapping[brand] = next(
            (
                "-".join(tokens[:k])
                for k in range(1, len(tokens))
                if "-".join(tokens[:k]) in parents
            ),
            brand,
        )
    return mapping


def add_brand_family(df: pd.DataFrame, min_family_sales: int = MIN_FAMILY_SALES) -> pd.DataFrame:
    """Return a copy with ``brand_family`` added (``unknown``/``unbranded`` map to themselves)."""
    mapping = brand_family_map(df["brand_clean"], min_family_sales)
    return df.assign(brand_family=df["brand_clean"].map(mapping))
