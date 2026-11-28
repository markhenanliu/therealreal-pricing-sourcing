# Data Dictionary: `data/raw/part-0*.parquet`

One row per sold listing, as estimated by Grips Intelligence from crawls of therealreal.com. 3,235,839 rows, 10 Feb 2025 – 17 Oct 2026.

| Column | Type | Description | Missing | Notes |
|---|---|---|---|---|
| `date` | date | Date the item was recorded as sold | 0% | Some spike days look like crawl backfill (2, 6, 25 Mar 2026); see PROPOSAL §2 |
| `listing_id` | string (numeric) | TRR listing ID | 0% | Assigned in time order, so it proxies listing date. 34,956 IDs appear twice |
| `title` | string | Listing title without the brand, e.g. "Classic Medium Double Flap Bag" | <0.01% | Median 4 words. Contains model, material, size words, "Vintage", "w/ Tags", sometimes year. No condition grade, no shoe size |
| `category_1` | string | Top level from URL: `women` or `jewelry` | 0% | |
| `category_2` | string | Second level: `handbags`, `shoes`, `rings`, `necklaces`, … | <0.01% | 16 values; several tiny jewelry ones (<20 rows) |
| `subcategory` | string | Third level: `crossbody-bags`, `pumps`, `stud`, … | 0.4% | 75 values |
| `brand_slug` | string | Brand parsed from the URL slug, e.g. `louis-vuitton` | 6.6% | Includes non-brand words for unbranded jewelry: `ring`, `earrings`, `necklace`, `bracelet`, `pendant` |
| `listing_slug` | string | URL slug: brand + title + 5-character code | 0% | Useful for brand recovery |
| `price_usd` | float | Sold price in US dollars | <0.01% | 408 zeros; prices ending .25/.50/.75 suggest percentage markdowns |
| `units` | int | Units sold | 0% | Always 1 |
| `revenue_usd` | float | `price_usd × units` | <0.01% | Identical to `price_usd` |

## Derived fields

| Field | Definition | Notebook |
|---|---|---|
| `is_duplicate` | Later occurrence of a `listing_id` already seen | 02 |
| `in_broken_window` | Date falls in the broken window set by the rule in PROPOSAL §2: 18 Feb – 3 Apr 2026 (notebook 02) | 02 |
| `brand_clean` | 02: `brand_slug` lowercased; generic words (ring, earrings, …) → `unbranded`; missing → `unknown`. 03: missing brands recovered from the start of `listing_slug` (`trr.features.recover_brand`); jewelry with no brand anywhere → `unbranded` | 02 / 03 |
| `brand_source` | Where `brand_clean` came from: `slug_field` (original brand), `slug_prefix` (recovered from the URL slug), `unbranded` (jewelry, no brand found), `unknown` (handbag or shoe, no brand found) | 03 |
| `brand_family` | Parent brand: sub-lines, collaborations and parsing variants rolled up to the shortest leading slug part with ≥ 1,000 sales (`prada-sport` → `prada`, `gucci-x-adidas` → `gucci`). Use for brand-level indices and the scorecard. Limits: collaborations go to the first-named brand (`new-balance-x-miu-miu` → `new-balance`); `yves-saint-laurent` and `saint-laurent` stay separate | 03 |
| `markdown_flag` | `price_usd` has cents of .25, .50 or .75 (a percentage discount on a round list price; a lower bound on markdowns) | 06 |
| `est_list_date` | Earliest date on which the running maximum of daily `listing_id`s passes this ID; missing for IDs older than the data | 06 |
| `dom` | **DOM (days on market)** = `date − est_list_date`, in days; never negative | 06 |
| `in_dom_cohort` | Listed 1 Aug 2025 – 31 May 2026 and not sold in the broken window; DOM medians and shares use only these rows | 06 |
| `sold_within_30d` | In the DOM cohort and `dom ≤ 30` | 06 |
| `pred_log_price` | Hedonic prediction-fit estimate of log price from item attributes only | 04 |

## Title features: `data/processed/title_features.parquet` (notebook 03)

One row per clean `listing_id` (3,200,268). Join onto the clean table with `on="listing_id", validate="1:1"`. It has no `brand_clean` column, so nothing clashes. Built by `trr.title_features.build_title_features`.

| Column | Definition |
|---|---|
| `brand_recovered` | `brand_clean` after slug recovery (see `brand_clean` above) |
| `brand_source`, `brand_family` | As defined above |
| `model` | Named model or line, e.g. `hermes_birkin`, `chanel_classic_flap`, `lv_neverfull`, `cartier_love`. 77 handbag models across 13 houses, 6 shoe lines, 6 jewelry houses; `other` when none matches; `n/a` outside those categories |
| `material` | Handbags and shoes: `exotic`, `exotic_look` (prints or embossing of exotic skins), `patent`, `suede`, `canvas` (incl. coated monogram canvas; "Monogram" with a leather word and no canvas word counts as leather), `nylon`, `textile` ("Lace-Up" is a closure, not lace), else `leather` (also when nothing is stated); `n/a` for jewelry |
| `is_exotic` | `material == "exotic"` |
| `size_word` | Handbags: `nano_micro`, `mini`, `small`, `medium`, `large`, `jumbo_maxi` (LV PM/MM/GM/BB mapped in), else `none`; `n/a` otherwise |
| `metal` | Jewelry: `platinum`, `gold_19k_24k`, `gold_18k`, `gold_14k`, `gold_10k_or_less`, else `none`; `n/a` otherwise |
| `carat_weight`, `has_carat` | Jewelry: stated carat weight (`2.00ctw` → 2.0), 0 if none |
| `main_stone` | Jewelry: first stone group named in the title: `diamond`, `precious_color` (sapphire, emerald, ruby), `pearl`, `other_gem`, `costume` (crystal, resin, enamel, faux…), else `none` |
| `is_lab_grown` | Jewelry title says lab-grown or lab-created |
| `shoe_embellished`, `shoe_studded`, `shoe_printed`, `shoe_glitter_metallic` | Shoe title details |
| `is_vintage`, `has_tags` | Title says "vintage"; "w/ tags" |
| `year`, `year_bucket` | 4-digit year in the title (model names excluded: Gucci Horsebit 1955, Jackie 1961, 1973, Tennis 1977; Prada Re-Edition 1978–2005; Coach 1941; Bottega Veneta Lauren 1980); bucket `pre_2000`, `y2000_2014`, `y2015_2019`, `y2020_plus`, else `none` |
| `tf_*` | Model-ready numeric columns: one 0/1 indicator per non-reference level with ≥ 200 rows, the flags as 0/1, and `tf_log_carat = log(1 + carat_weight)`. References: model `other`, material `leather`, size `none`, metal `none`, stone `none`, year `none`. Pass `feature_cols=[c for c in df if c.startswith("tf_")]` to `HedonicOLS` |

## Sell metrics: `data/processed/sell_metrics_*.parquet` (notebook 06)

`sell_metrics_listing.parquet`: one row per clean `listing_id` with `est_list_date`, `dom`, `in_dom_cohort`, `sold_within_30d`, `markdown_flag` (defined above).

`sell_metrics_segment.parquet`: one row per segment, built by `trr.sell_metrics.build_segment_table`.

| Column | Definition |
|---|---|
| `level` | `brand_category` (brand family × `category_2`; `subcategory` is empty) or `brand_subcategory` |
| `brand_family`, `category_2`, `subcategory` | Segment keys |
| `sales`, `sales_recent` | All clean sales; sales since 18 Apr 2026 (last 6 months) |
| `dom_sales` | Sales in the DOM cohort |
| `median_dom`, `share_sold_30d` | On the DOM cohort |
| `median_dom_normal_days` | Same median without the 34 isolated abnormal crawl days (sensitivity check) |
| `markdown_share`, `markdown_share_recent` | Share of sales with `markdown_flag`, all sales and since 18 Apr 2026 |
| `sales_aug_oct_2025`, `sales_aug_oct_2026`, `yoy_growth` | Sales 1 Aug – 17 Oct of each year and the growth between them (supply growth; early Aug 2025 has crawl spikes, see notebook 02) |
