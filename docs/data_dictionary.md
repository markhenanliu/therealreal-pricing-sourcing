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
| `in_broken_window` | Date falls in the broken window set by the rule in PROPOSAL §2 (provisionally 18 Feb – 4 Apr 2026) | 02 |
| `brand_clean` | 02: `brand_slug` lowercased; generic words (ring, earrings, …) → `unbranded`; missing → `unknown`. 03: missing brands recovered from the start of `listing_slug` (`trr.features.recover_brand`); jewelry with no brand anywhere → `unbranded` | 02 / 03 |
| `brand_source` | Where `brand_clean` came from: `slug_field` (original brand), `slug_prefix` (recovered from the URL slug), `unbranded` (jewelry, no brand found), `unknown` (handbag or shoe, no brand found) | 03 |
| `brand_family` | Parent brand: sub-lines, collaborations and parsing variants rolled up to the shortest leading slug part with ≥ 1,000 sales (`prada-sport` → `prada`, `gucci-x-adidas` → `gucci`). Use for brand-level indices and the scorecard. Limits: collaborations go to the first-named brand (`new-balance-x-miu-miu` → `new-balance`); `yves-saint-laurent` and `saint-laurent` stay separate | 03 |
| `markdown_flag` | `price_usd` has cents of .25, .50 or .75 | 06 |
| `est_list_date` | Earliest date on which the running maximum of daily `listing_id`s passes this ID; missing for IDs older than the data | 06 |
| `dom` | **DOM (days on market)** = `date − est_list_date`; used only for items listed Aug 2025 – May 2026 (see PROPOSAL §4) | 06 |
| `pred_log_price` | Hedonic prediction-fit estimate of log price from item attributes only | 04 |
