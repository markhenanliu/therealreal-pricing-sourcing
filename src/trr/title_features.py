"""Track A: item attributes extracted from listing titles (notebook 03).

Titles name the model and materials but usually not the brand, e.g.
"Classic Medium Double Flap Bag" or "18K 2.00ctw Diamond Hoop Earrings". This module
turns them into attributes in two forms:

- **Readable columns** for charts and the scorecard: ``model``, ``material``,
  ``size_word``, ``metal``, ``main_stone``, ``carat_weight``, ``year``,
  ``year_bucket`` and true/false flags.
- **Model-ready columns** prefixed ``tf_``: 0/1 indicators (one per non-reference
  level) and numeric terms, so Track B can pass
  ``feature_cols=[c for c in df if c.startswith("tf_")]`` to ``HedonicOLS``.

Attributes are only looked for where they make sense: models and sizes in handbags
(models also for a few shoe and jewelry lines), materials in handbags and shoes,
metal, carats and stones in jewelry. Everywhere else the readable column is
``"n/a"`` and every matching ``tf_`` column is 0, so the subcategory terms in the
model absorb the difference.

Reference levels (no ``tf_`` column): ``model = "other"``, ``material = "leather"``,
``size_word = "none"``, ``metal = "none"``, ``main_stone = "none"``,
``year_bucket = "none"``. A coefficient on ``tf_material_exotic`` is therefore the
price ratio of an exotic-skin item against a leather one in the same subcategory.

Dictionaries were built from the most frequent title words per brand and from Track
B's Ridge title terms (``reports/04_title_terms_for_track_a.csv``).
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from trr.features import add_brand_family, recover_brand

NA = "n/a"

# --------------------------------------------------------------------------- dictionaries
# Each entry: (category_2 it applies to, brand_family, model label, regex on the
# normalized title). The first matching entry wins, so list specific patterns first.
MODELS: list[tuple[str, str, str, str]] = [
    # Hermès handbags
    ("handbags", "hermes", "hermes_birkin", r"\bbirkin\b"),
    ("handbags", "hermes", "hermes_kelly", r"\bkelly\b"),
    ("handbags", "hermes", "hermes_constance", r"\bconstance\b"),
    ("handbags", "hermes", "hermes_evelyne", r"\bevelyne\b"),
    ("handbags", "hermes", "hermes_picotin", r"\bpicotin\b"),
    ("handbags", "hermes", "hermes_lindy", r"\blindy\b"),
    ("handbags", "hermes", "hermes_garden_party", r"\bgarden party\b"),
    ("handbags", "hermes", "hermes_herbag", r"\bherbag\b"),
    ("handbags", "hermes", "hermes_bolide", r"\bbolide\b"),
    # Chanel handbags
    ("handbags", "chanel", "chanel_boy", r"\bboy\b"),
    ("handbags", "chanel", "chanel_19", r"\b19\b"),
    ("handbags", "chanel", "chanel_22", r"\b22\b"),
    ("handbags", "chanel", "chanel_gabrielle", r"\bgabrielle\b"),
    ("handbags", "chanel", "chanel_reissue", r"\breissue\b|\b2\.55\b"),
    ("handbags", "chanel", "chanel_wallet_on_chain", r"\bwallet on chain\b|\bwoc\b"),
    (
        "handbags",
        "chanel",
        "chanel_classic_flap",
        r"\bclassic\b.*\bflap\b|\b(?:double|single) flap\b",
    ),
    ("handbags", "chanel", "chanel_grand_shopping", r"\bgrand shopping\b|\bgst\b"),
    ("handbags", "chanel", "chanel_deauville", r"\bdeauville\b"),
    ("handbags", "chanel", "chanel_coco_handle", r"\bcoco handle\b"),
    # Louis Vuitton handbags
    ("handbags", "louis-vuitton", "lv_capucines", r"\bcapucines\b"),
    ("handbags", "louis-vuitton", "lv_onthego", r"\bonthego\b|\bon the go\b"),
    ("handbags", "louis-vuitton", "lv_neverfull", r"\bneverfull\b"),
    ("handbags", "louis-vuitton", "lv_speedy", r"\bspeedy\b"),
    ("handbags", "louis-vuitton", "lv_keepall", r"\bkeepall\b"),
    ("handbags", "louis-vuitton", "lv_alma", r"\balma\b"),
    ("handbags", "louis-vuitton", "lv_pochette_metis", r"\bpochette metis\b"),
    ("handbags", "louis-vuitton", "lv_multi_pochette", r"\bmulti pochette\b"),
    ("handbags", "louis-vuitton", "lv_noe", r"\bneonoe\b|\bnoe\b"),
    ("handbags", "louis-vuitton", "lv_pochette_accessoires", r"\bpochette accessoires\b"),
    ("handbags", "louis-vuitton", "lv_favorite", r"\bfavorite\b"),
    ("handbags", "louis-vuitton", "lv_artsy", r"\bartsy\b"),
    # Gucci handbags
    ("handbags", "gucci", "gucci_marmont", r"\bmarmont\b"),
    ("handbags", "gucci", "gucci_dionysus", r"\bdionysus\b"),
    ("handbags", "gucci", "gucci_jackie", r"\bjackie\b"),
    ("handbags", "gucci", "gucci_ophidia", r"\bophidia\b"),
    ("handbags", "gucci", "gucci_soho", r"\bsoho\b"),
    ("handbags", "gucci", "gucci_horsebit_1955", r"\bhorsebit 1955\b"),
    ("handbags", "gucci", "gucci_bamboo", r"\bbamboo\b"),
    ("handbags", "gucci", "gucci_sylvie", r"\bsylvie\b"),
    # Dior handbags
    ("handbags", "christian-dior", "dior_lady_dior", r"\blady dior\b"),
    ("handbags", "christian-dior", "dior_saddle", r"\bsaddle\b"),
    ("handbags", "christian-dior", "dior_book_tote", r"\bbook tote\b|\bbook\b"),
    ("handbags", "christian-dior", "dior_diorama", r"\bdiorama\b"),
    ("handbags", "christian-dior", "dior_caro", r"\bcaro\b"),
    ("handbags", "christian-dior", "dior_montaigne", r"\bmontaigne\b"),
    # Prada, Saint Laurent, Bottega Veneta, Fendi, Celine, Goyard, Loewe, Balenciaga
    ("handbags", "prada", "prada_galleria", r"\bgalleria\b"),
    ("handbags", "prada", "prada_re_edition", r"\bre edition\b"),
    ("handbags", "prada", "prada_cleo", r"\bcleo\b"),
    ("handbags", "saint-laurent", "ysl_sac_de_jour", r"\bsac de jour\b"),
    ("handbags", "saint-laurent", "ysl_loulou", r"\bloulou\b"),
    ("handbags", "saint-laurent", "ysl_lou_camera", r"\blou camera\b|\blou\b"),
    ("handbags", "saint-laurent", "ysl_kate", r"\bkate\b"),
    ("handbags", "saint-laurent", "ysl_niki", r"\bniki\b"),
    ("handbags", "saint-laurent", "ysl_envelope", r"\benvelope\b"),
    ("handbags", "bottega-veneta", "bv_jodie", r"\bjodie\b"),
    ("handbags", "bottega-veneta", "bv_cassette", r"\bcassette\b"),
    ("handbags", "bottega-veneta", "bv_pouch", r"\bpouch\b"),
    ("handbags", "bottega-veneta", "bv_arco", r"\barco\b"),
    ("handbags", "bottega-veneta", "bv_andiamo", r"\bandiamo\b"),
    ("handbags", "fendi", "fendi_peekaboo", r"\bpeekaboo\b"),
    ("handbags", "fendi", "fendi_baguette", r"\bbaguette\b"),
    ("handbags", "fendi", "fendi_mon_tresor", r"\bmon tresor\b"),
    ("handbags", "celine", "celine_luggage", r"\bluggage\b"),
    ("handbags", "celine", "celine_classic_box", r"\bclassic box\b|\bbox\b"),
    ("handbags", "celine", "celine_belt", r"\bbelt bag\b"),
    ("handbags", "celine", "celine_phantom", r"\bphantom\b"),
    ("handbags", "celine", "celine_trapeze", r"\btrapeze\b"),
    ("handbags", "celine", "celine_triomphe", r"\btriomphe\b"),
    # Titles write "St.Louis" or "St. Louis"; normalize_title keeps the full stop.
    ("handbags", "goyard", "goyard_st_louis", r"\bst\.? ?louis\b|\bsaint louis\b"),
    ("handbags", "goyard", "goyard_artois", r"\bartois\b"),
    ("handbags", "goyard", "goyard_anjou", r"\banjou\b"),
    ("handbags", "loewe", "loewe_puzzle", r"\bpuzzle\b"),
    ("handbags", "loewe", "loewe_flamenco", r"\bflamenco\b"),
    ("handbags", "loewe", "loewe_hammock", r"\bhammock\b"),
    ("handbags", "balenciaga", "balenciaga_city", r"\bcity\b"),
    ("handbags", "balenciaga", "balenciaga_hourglass", r"\bhourglass\b"),
    ("handbags", "balenciaga", "balenciaga_cagole", r"\bcagole\b"),
    # Shoes with a named model
    ("shoes", "valentino", "valentino_rockstud", r"\brockstud\b"),
    ("shoes", "hermes", "hermes_oran", r"\boran\b"),
    ("shoes", "hermes", "hermes_oasis", r"\boasis\b"),
    ("shoes", "balenciaga", "balenciaga_triple_s", r"\btriple s\b"),
    ("shoes", "balenciaga", "balenciaga_speed", r"\bspeed\b"),
    ("shoes", "golden-goose", "golden_goose_superstar", r"\bsuperstar\b|\bsuper star\b"),
    # Jewelry lines (any jewelry category_2)
    ("jewelry", "cartier", "cartier_love", r"\blove\b"),
    ("jewelry", "cartier", "cartier_juste_un_clou", r"\bjuste un clou\b"),
    ("jewelry", "cartier", "cartier_trinity", r"\btrinity\b"),
    ("jewelry", "cartier", "cartier_panthere", r"\bpanthere\b"),
    ("jewelry", "van-cleef-arpels", "vca_perlee", r"\bperlee\b"),
    ("jewelry", "van-cleef-arpels", "vca_frivole", r"\bfrivole\b"),
    ("jewelry", "van-cleef-arpels", "vca_alhambra", r"\balhambra\b"),
    ("jewelry", "tiffany-co", "tiffany_t", r"\btiffany t\b|\bt wire\b|\bt smile\b"),
    ("jewelry", "tiffany-co", "tiffany_heart_tag", r"\bheart tag\b|\breturn to tiffany\b"),
    ("jewelry", "tiffany-co", "tiffany_atlas", r"\batlas\b"),
    ("jewelry", "tiffany-co", "tiffany_elsa_peretti", r"\belsa peretti\b|\bbone cuff\b|\bbean\b"),
    ("jewelry", "david-yurman", "dy_albion", r"\balbion\b"),
    ("jewelry", "david-yurman", "dy_cable", r"\bcable\b"),
    ("jewelry", "hermes", "hermes_clic_h", r"\bclic\b"),
    # Own label: sharing "hermes_kelly" with the bag rule would give Kelly bags and
    # Kelly bracelets one shared price ratio.
    ("jewelry", "hermes", "hermes_kelly_jewelry", r"\bkelly\b"),
    ("jewelry", "bvlgari", "bvlgari_serpenti", r"\bserpenti\b"),
    ("jewelry", "bvlgari", "bvlgari_b_zero1", r"\bb\.? ?zero ?1\b"),
]

# Materials for handbags and shoes, in priority order (first match wins).
EXOTIC_WORDS = (
    r"(?:crocodile|alligator|python|ostrich|lizard|snakeskin|stingray|karung|niloticus|porosus)"
)
LOOK_WORDS = r"(?:embossed|print\w*|effect|stamped|faux|pattern)"
MATERIALS: list[tuple[str, str]] = [
    # "Snakeskin Animal Print Pumps", "Python-Embossed Leather": a look, not a real skin.
    ("exotic_look", rf"\b{EXOTIC_WORDS}\b.*\b{LOOK_WORDS}\b|\b{LOOK_WORDS}\b.*\b{EXOTIC_WORDS}\b"),
    ("exotic", rf"\b{EXOTIC_WORDS}\b"),
    ("patent", r"\bpatent\b|\bvernis\b"),
    ("suede", r"\bsuede\b|\bnubuck\b"),
    # "LV Monogram Leather Loafers", "Lambskin Monogram Sade": monogram names the logo,
    # the material is leather. Only when no canvas word is present.
    (
        "leather",
        r"^(?!.*\b(?:canvas|toile|coated|gg supreme|damier)\b)(?=.*\bmonogram\b)"
        r".*\b(?:leather|lambskin|calfskin|empreinte|grain de poudre|matelasse|caviar)\b",
    ),
    (
        "canvas",
        r"\b(?:canvas|monogram|damier|gg supreme|toile|goyardine|zucca|zucchino|oblique)\b",
    ),
    ("nylon", r"\bnylon\b|\btessuto\b"),
    (
        "textile",
        # "lace" but not "Lace-Up" (normalized to "lace up"), a closure, not a fabric.
        r"\b(?:satin|tweed|denim|raffia|straw|velvet|jacquard|lace(?! up\b)|mesh|knit|wool|silk"
        r"|felt|shearling)\b",
    ),
    (
        "leather",
        r"\b(?:leather|lambskin|calfskin|caviar|togo|clemence|epsom|swift|saffiano"
        r"|intrecciato|epi)\b",
    ),
]

# Handbag size words, in priority order. LV uses PM/MM/GM (petit/moyen/grand) and BB.
SIZES: list[tuple[str, str]] = [
    ("nano_micro", r"\bnano\b|\bmicro\b|\bxs\b"),
    ("mini", r"\bmini\b|\bbb\b"),
    ("jumbo_maxi", r"\bjumbo\b|\bmaxi\b|\bxl\b|\bxxl\b"),
    ("small", r"\bsmall\b|\bpm\b|\bpetite?\b"),
    ("medium", r"\bmedium\b|\bmm\b"),
    ("large", r"\blarge\b|\bgm\b|\bgiant\b"),
]

# Jewelry metal (gold karat or platinum), in priority order.
METALS: list[tuple[str, str]] = [
    ("platinum", r"\bplatinum\b|\bpt ?950\b"),
    ("gold_19k_24k", r"\b(?:19|20|21|22|23|24)k\b"),
    ("gold_18k", r"\b18k\b"),
    ("gold_14k", r"\b14k\b"),
    ("gold_10k_or_less", r"\b(?:9|10)k\b"),
]

# Main stone: the first stone named in the title.
STONES: dict[str, str] = {
    "diamond": r"diamonds?",
    "precious_color": r"sapphires?|emeralds?|rub(?:y|ies)",
    "pearl": r"pearls?",
    "other_gem": (
        r"onyx|turquoise|amethyst|topaz|opal|coral|jade|jadeite|aquamarine|tourmaline|garnet"
        r"|citrine|tanzanite|malachite|lapis|spinel|morganite|peridot|quartz|moonstone"
        r"|chalcedony|labradorite|agate|carnelian"
    ),
    "costume": r"crystals?|strass|resin|enamel|faux|rhinestones?|cz|cubic zirconia|glass",
}

# Shoe details (0/1).
SHOE_DETAILS: dict[str, str] = {
    "embellished": r"\b(?:crystal|embellish\w*|strass|jewel\w*|pearl|beaded)\b",
    "studded": r"\b(?:stud\w*|spike\w*|rockstud)\b",
    "printed": r"\b(?:print\w*|pattern|animal|graphic|logo|monogram)\b",
    "glitter_metallic": r"\b(?:glitter|metallic|sequin\w*|lame)\b",
}

YEAR_BUCKETS = (
    (0, "none"),
    (2000, "pre_2000"),
    (2015, "y2000_2014"),
    (2020, "y2015_2019"),
    (3000, "y2020_plus"),
)

# Phrases with 4-digit numbers that are model names, not years: Gucci Horsebit 1955,
# Bamboo 1947, Jackie 1961, Gucci 1973, Tennis 1977, Sylvie 1969; Coach 1941; Prada
# Re-Edition 1978/1995/2000/2005; Bottega Veneta Lauren 1980. Removed before the year
# is read, so "Re-Edition 2005 Mini 2023" gives 2023.
NOT_YEARS = (
    r"horsebit 1955|coach 1941|\b1941\b|\b1955\b|\b1947\b|\b1961\b|\b1973\b"
    r"|tennis 1977|sylvie 1969|lauren 1980|re edition (?:19|20)\d\d"
)


# --------------------------------------------------------------------------- helpers
def normalize_title(titles: pd.Series) -> pd.Series:
    """Lowercase, strip accents, and keep letters, digits, '.', '/' and spaces.

    "Panthère de Cartier" -> "panthere de cartier"; "Re-Edition 2005" -> "re edition 2005";
    "Walk'n'Dior" -> "walk n dior"; "1.90ctw" stays "1.90ctw".
    """

    def one(text: object) -> str:
        if not isinstance(text, str):
            return ""
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        text = re.sub(r"[^a-z0-9./ ]+", " ", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    return titles.map(one)


def _first_match(text: pd.Series, rules: list[tuple[str, str]], default: str) -> pd.Series:
    """Label of the first rule whose regex matches; ``default`` if none."""
    out = pd.Series(default, index=text.index, dtype=object)
    todo = pd.Series(True, index=text.index)
    for label, pattern in rules:
        hit = todo & text.str.contains(pattern, regex=True)
        out[hit] = label
        todo &= ~hit
    return out


def _first_stone(text: pd.Series) -> pd.Series:
    """Stone group named earliest in the title, or ``none``."""
    positions = pd.DataFrame(
        {
            # Length of the text before the first match = its position; NaN if no match.
            label: text.str.extract(rf"^(.*?)\b(?:{pattern})\b")[0].str.len().astype(float)
            for label, pattern in STONES.items()
        },
        index=text.index,
    ).fillna(np.inf)
    best = positions.idxmin(axis=1)
    return best.where(np.isfinite(positions.min(axis=1)), "none")


def _year(text: pd.Series) -> pd.Series:
    cleaned = text.str.replace(NOT_YEARS, " ", regex=True)
    found = cleaned.str.extract(r"\b(19[4-9]\d|20[0-2]\d)(?:s\b|\b)")[0]
    return pd.to_numeric(found, errors="coerce").astype("Int16")


def _year_bucket(year: pd.Series) -> pd.Series:
    out = pd.Series("none", index=year.index, dtype=object)
    known = year.notna()
    edges = [b for b, _ in YEAR_BUCKETS[1:]]
    labels = [lab for _, lab in YEAR_BUCKETS[1:]]
    out[known] = pd.cut(
        year[known].astype(int), bins=[0, *edges], right=False, labels=labels
    ).astype(str)
    return out


# --------------------------------------------------------------------------- extraction
def extract_title_features(df: pd.DataFrame) -> pd.DataFrame:
    """Readable attribute columns, one row per input row (same index).

    Needs ``title``, ``category_1``, ``category_2`` and ``brand_family``
    (from ``trr.features.add_brand_family``).
    """
    missing = {"title", "category_1", "category_2", "brand_family"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    text = normalize_title(df["title"])
    cat2 = df["category_2"].astype(str)
    is_bag = cat2.eq("handbags")
    is_shoe = cat2.eq("shoes")
    is_jewelry = df["category_1"].eq("jewelry")
    family = df["brand_family"].astype(str)

    out = pd.DataFrame(index=df.index)

    # Model: brand-specific, first match wins within each (category, brand) group.
    model = pd.Series(NA, index=df.index, dtype=object)
    model[is_bag | is_shoe | is_jewelry] = "other"
    for scope, brand, label, pattern in MODELS:
        scope_mask = is_jewelry if scope == "jewelry" else cat2.eq(scope)
        mask = scope_mask & family.eq(brand) & model.eq("other")
        if mask.any():
            hit = text[mask].str.contains(pattern, regex=True)
            model[hit.index[hit]] = label
    out["model"] = model

    bag_or_shoe = is_bag | is_shoe
    out["material"] = NA
    out.loc[bag_or_shoe, "material"] = _first_match(text[bag_or_shoe], MATERIALS, "leather")
    # Exotic skins get their own flag too, since they drive the largest price gaps.
    out["is_exotic"] = out["material"].eq("exotic")

    out["size_word"] = NA
    out.loc[is_bag, "size_word"] = _first_match(text[is_bag], SIZES, "none")

    out["metal"] = NA
    out.loc[is_jewelry, "metal"] = _first_match(text[is_jewelry], METALS, "none")
    carat = text.str.extract(r"(\d+(?:\.\d+)?|\.\d+)\s?ct(?:w|tw)?\b")[0]
    out["carat_weight"] = pd.to_numeric(carat, errors="coerce").where(is_jewelry).fillna(0.0)
    out["has_carat"] = out["carat_weight"].gt(0)
    out["main_stone"] = NA
    out.loc[is_jewelry, "main_stone"] = _first_stone(text[is_jewelry])
    out["is_lab_grown"] = is_jewelry & text.str.contains(r"\blab ?(?:grown|created)\b", regex=True)

    for name, pattern in SHOE_DETAILS.items():
        out[f"shoe_{name}"] = is_shoe & text.str.contains(pattern, regex=True)

    out["is_vintage"] = text.str.contains(r"\bvintage\b", regex=True)
    out["has_tags"] = text.str.contains(r"\bw/ ?tags\b|\bwith tags\b|\bnwt\b", regex=True)
    out["year"] = _year(text)
    out["year_bucket"] = _year_bucket(out["year"])
    return out


# Readable column -> reference level (no tf_ column is made for it).
CATEGORICAL_REFERENCES = {
    "model": "other",
    "material": "leather",
    "size_word": "none",
    "metal": "none",
    "main_stone": "none",
    "year_bucket": "none",
}
FLAG_COLUMNS = (
    "is_lab_grown",
    "shoe_embellished",
    "shoe_studded",
    "shoe_printed",
    "shoe_glitter_metallic",
    "is_vintage",
    "has_tags",
)


def model_columns(features: pd.DataFrame, min_count: int = 200) -> pd.DataFrame:
    """``tf_`` columns for regression: 0/1 indicators plus ``tf_log_carat``.

    One indicator per level of each categorical column, except its reference level and
    ``n/a``. Levels with fewer than ``min_count`` rows are folded into the reference so
    every coefficient rests on enough sales. ``material = exotic`` is covered by
    ``tf_material_exotic``, so ``is_exotic`` gets no separate column.
    """
    cols: dict[str, np.ndarray] = {}
    for column, reference in CATEGORICAL_REFERENCES.items():
        counts = features[column].value_counts()
        for level in sorted(counts.index):
            if level in (reference, NA) or counts[level] < min_count:
                continue
            cols[f"tf_{column}_{level}"] = features[column].eq(level).to_numpy(np.int8)
    for flag in FLAG_COLUMNS:
        cols[f"tf_{flag}"] = features[flag].to_numpy(np.int8)
    cols["tf_log_carat"] = np.log1p(features["carat_weight"].to_numpy(np.float32))
    return pd.DataFrame(cols, index=features.index)


# --------------------------------------------------------------------------- table
def build_title_features(clean: pd.DataFrame, min_count: int = 200) -> pd.DataFrame:
    """The ``title_features.parquet`` table: one row per ``listing_id``.

    Runs brand recovery and brand families on the full clean table, then extracts
    title attributes. Brand columns are renamed so they join onto the clean table
    without clashing: ``brand_recovered`` (recovered ``brand_clean``),
    ``brand_source`` and ``brand_family``.
    """
    branded = add_brand_family(recover_brand(clean))
    features = extract_title_features(branded)
    table = pd.concat(
        [
            branded[["listing_id"]],
            branded[["brand_clean", "brand_source", "brand_family"]].rename(
                columns={"brand_clean": "brand_recovered"}
            ),
            features,
            model_columns(features, min_count=min_count),
        ],
        axis=1,
    )
    return table.reset_index(drop=True)
