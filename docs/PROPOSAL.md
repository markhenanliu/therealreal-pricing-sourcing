# Project Proposal: Pricing & Sourcing for The RealReal

**Course:** Retail Analytics (UCLA Anderson, Fall 2026) · **Team:** Mark Liu, Sara Sun, Cynthia · **Due:** Tue 1 Dec 2026, 1:00 pm (slides + code submitted before class)
**Status:** v2 (lean scope), 17 Nov 2026. Living document: record changes in the decision log at the bottom. The earlier, broader v1 is in git history (commit `1e94094`).

> **What changed from v1:** one storyline, two deliverables. We keep the **hedonic pricing model** (with brand price indices) and a **descriptive sourcing scorecard**. We cut the sell-speed classifier and the volume forecast; sell speed and markdowns become simple descriptive metrics. This frees one teammate to own the presentation (30 of 100 points) and the managerial sections.

---

## 1. The business question

The RealReal (TRR) is a luxury consignment marketplace. It doesn't buy inventory; **supply (consignors sending items in) is its binding constraint**, and its main levers are **how to price** and **what to source**. As TRR data scientists we answer:

1. **Pricing:** what is an item worth, and what in its title moves the price? How have prices moved over time, holding the item constant? → *hedonic price model* and *brand price indices*.
2. **Sourcing:** which brand × subcategory segments should the sales team chase, price to move, or deprioritize? → *sourcing scorecard* built from the price indices, sell speed, markdown share and supply growth.

Course challenge addressed: **assortment structure optimization**. For a marketplace, assortment is set by sourcing, and the pricing model supplies the value signal.

---

## 2. The data at a glance

Source: Grips Intelligence web-crawl estimates of TRR sold listings. Three parquet files, 3,235,839 rows, 11 columns, 10 Feb 2025 – 17 Oct 2026. Columns in [`data_dictionary.md`](data_dictionary.md).

| Fact | Value |
|---|---|
| Rows / unique listings | 3,235,839 raw / 3,200,762 unique `listing_id`s; 3,200,268 after cleaning (notebook 02) |
| Categories | Women's shoes 52%, handbags 31%, jewelry 17% |
| Brands (`brand_slug`) | 7,342 values (7,327 named brands in `brand_clean`); top 20 brands = 46% of sales |
| Price | median $230, mean $586, max $375,000 (clean data) |
| `units` | always 1 → a transaction log, not a sales panel |

### Signals from exploratory checks (recomputed in notebook 01 on the clean data, 17 Nov 2026)

- **Listing date can be recovered.** `listing_id` is assigned in time order, so it tells us roughly when an item was listed. That gives an estimated **DOM (days on market**, listing → sale) for 89% of sales. For items listed Aug 2025 – May 2026 the median is 50 days (handbags 41, shoes 53). Longchamp and Coach bags 33 and 36 days; Chanel and Hermès 53 and 60.
- **Markdowns can be spotted.** ~28% of prices end in .25 / .50 / .75 (e.g. $232.50 = 75% of $310), the footprint of a percentage discount on a round list price. Share jumps from 20% (sold within 30 days) to 37% (after 30 days). For handbags it rose from 21.2% (Jul 2025) to 42.0% (Aug 2026); for shoes from 22.6% to 37.8%.
- **Chanel case at scale.** Median Classic Medium Double Flap rose from $5,035 (Feb 2025) to $5,540 over the last 3 months (+10%; Oct 2026 is a partial month). A plain median mixes price and mix changes; the hedonic index separates them.
- **Supply is shifting.** 1 Aug – 17 Oct, **YoY (year-over-year)**: Coach +50%, Hermès +18%, Celine +13%, Fendi −17%, Louboutin −11%; handbags −4%, shoes +5%, jewelry +4%.

### Known data-quality issues (handled in notebook 02; details in [`DATA_QUALITY.md`](DATA_QUALITY.md))

| Issue | Size | Planned treatment |
|---|---|---|
| Duplicate `listing_id` | 34,956 listings appear more than once, 28,798 of them on both 2 and 6 Mar 2026; 2,171 have different prices across records | Drop invalid rows first, then keep the earliest occurrence: 35,058 rows dropped |
| Broken window Feb–Apr 2026 | **18 Feb – 3 Apr 2026**: 15 missing days, 6 short days, 3 spikes (2 Mar 33,429 rows, 25 Mar 31,036, 6 Mar 7,343 after dedupe, against a surrounding median of about 3.5–4.2k); 169,294 rows | Flag `in_broken_window`; exclude from volume and DOM metrics; keep for pricing |
| Course brief says "complete weeks only from July 2025" | Days before July 2025 are complete except 23 Apr 2025, but crawl problems cluster there: 19 of the 34 isolated abnormal days fall in Feb–Jun 2025, and complete weekly totals vary more (coefficient of variation 0.167 vs 0.124 from July) | **Settled by a robustness check (§7):** keep all rows; results hold without Feb–Jun 2025 except the overall price trend, so we make no claim about one and show brand indices from a July 2025 base as well as March 2025 |
| Monday volume above other days | 23% above an average day on raw daily counts, 13% once abnormal days are removed; 34 isolated abnormal days outside the window (`is_isolated_abnormal_day`) | Analyse volume weekly or monthly, not daily |
| Generic words in `brand_slug` | "ring" 12.6k, "earrings" 12.6k, "necklace" 9.4k, also "bracelet", "pendant" | Map to `unbranded`; recover brand from title where possible |
| Missing brand | 6.6% of rows; 28.5% of jewelry vs 2.1% of women's items | `brand_clean = unknown` (Track B's rule); recover from title in notebook 03 (e.g. "Chanel Vintage 1984… Necklace") |
| Price = 0 or missing; title missing | 408 zero, 105 missing price (the same 105 rows lack a title); 513 rows | Dropped before dedupe |
| Very high prices | 299 items > $50k (croc Birkins, diamonds) | Real luxury tail: keep, model log price, check influence |
| Titles lack condition grade and shoe size | — | Limitation; condition is an external-data ask |

**Broken-window rule.** A day is abnormal if it is missing, or if its deduplicated row count is below 50% or above 200% of the median of the 28 surrounding days (14 before and 14 after, excluding the day itself and missing days). The window runs from the first to the last abnormal day in Feb–Apr 2026, merging abnormal days fewer than 7 days apart. Notebook 02 applies the rule: the window is **18 Feb – 3 Apr 2026** (inclusive), stored in `data/interim/broken_window.json` and in `BROKEN_WINDOW` in `src/trr/config.py`.

**Keeping numbers current.** The figures above were recomputed on the clean data by notebooks 01 and 02 (17 Nov 2026). Rerun them and update this section if the cleaning changes.

---

## 3. Plan by deliverable (assignment steps 1–8)

| Step | What we do | Course concepts applied |
|---|---|---|
| **1. Exploration** | Volume, revenue and price by category, brand and time. Brand concentration using **HHI (Herfindahl-Hirschman Index**, how concentrated sales are among a few brands). Weekly pattern. DOM and markdown distributions. | Five data families; transaction log vs sales panel (S1 p53–68). Seasonality checks (S2 p14–15) |
| **2. Data quality** | Dedupe, broken-window flag, brand cleaning, price filters, sale-date vs crawl-date check. Output `data/interim/sales_clean.parquet`. | Assignment 1 data-quality checks (S1 p70–73). Crawl caveats: crawled prices miss checkout codes; daily vs weekly files, listed vs paid prices (S4 p73–74). Structural breaks (S3 p44–45) |
| **3–4a. Title features** | Keyword dictionaries for the top brands' models (Classic Flap, Birkin, Neverfull, Marmont…), materials, size words, "Vintage", "w/ Tags", year; plus **TF-IDF (term frequency–inverse document frequency**, word-importance weights) on the full title. | Attribute-sourcing playbook (S2 p73). Product representation: one-hot attributes vs embeddings (S3 p79); attributes tagged by rule or **LLM** (large language model) and checked by hand (S3 p136). TF-IDF is not taught; it is used only as Track B's benchmark |
| **3–4b. Hedonic price model** | A future-month prediction fit compares an interpretable **OLS (ordinary least squares)** model with a `brand_family` median baseline, a TF-IDF Ridge benchmark, and scikit-learn's histogram gradient-boosted trees. A separate full-data OLS fit with month effects produces brand-family-by-category price indices and bootstrap intervals. | "Four questions, four tools": prediction (S2 p75). Report the baseline next to every model; out-of-sample evaluation (S3 p13); benchmark against a brand-only model (S3 p113). Ridge as the class's winning model and "features and validation mattered more than the algorithm" (S4 p8); gradient-boosted trees (S3 p38) |
| **3–4c. Sourcing scorecard** | For each brand family × category segment (e.g. Chanel handbags): price momentum (from the index fit), median DOM, markdown share, YoY supply growth, volume. Shown as a 2×2 (price momentum × sell speed). Optional k-means clustering on the same metrics. | Assortment metrics: SKU productivity, category share, depth (S2 p65–66). k-means and silhouette (S2 p102–107; S3 p102–108) |
| **5. Results & visuals** | Brand price indices (Chanel, Hermès, Louis Vuitton, Gucci…). Hedonic vs naive median index to show the **composition effect** (mix shifts distorting averages). Title attributes that move price. Model performance vs baseline. Sourcing 2×2. | Composition effects (S2 p30). Confounding: a raw attribute gap can be the brand in disguise (S3 p114). Chanel handbag case named in the project brief (S1 p100) |
| **6. Managerial implications** | Price guidance for consignors; where to send sales reps (which segments to chase); markdown policy (rising discounts erode take rate and consignor trust); which brands are gaining or losing resale value. | "Who should care and why"; "moving the needle ≥ statistical significance" (S1 p9). Answer, one chart, one method, then recommendation (S4 p57 mini-case format) |
| **7. External data** | Brand retail list prices; Google Trends / social interest; competitor resale prices (Fashionphile, Rebag, Vestiaire Collective, eBay); TRR internal list prices, markdown history, condition grades, unsold inventory, page views; macro and wealth indicators. | Five data families: interest and external data (S1 p53–68). Is the data known at decision time? (S3 p31). Search interest as an early signal (S3 p37, p65). Sales data hides unmet demand (S3 p66). Project data has no images; image features would need TRR's photos (S3 p109–110) |
| **8. Stakeholders** | TRR pricing, merchandising and supply-acquisition teams; consignors; buyers; luxury brands (resale value as brand strength, e.g. Fendi ↓ vs Hermès ↑); investors (TRR is listed). | Six-stakeholder framework (S1 p14–29). "Stakeholder \| Implication" table: who gains, who loses, what we recommend (S4 p57, p70). Ethics checklist for pricing that affects consignors (S4 p48–53) |

---

## 4. Model design

### Hedonic price model: two fits, two jobs

Month dummies can't be estimated for months the model hasn't seen, so one model can't both be tested on future months and produce month-by-month indices. We fit the same features twice:

1. **Prediction fit** ("what is this item worth?"): log sold price is modeled using `brand_family`, subcategory, brand × subcategory cells, Track A's title attributes, and a linear time control. Train through June 2026 and evaluate on July–October 2026. Compare the interpretable OLS with a like-for-like `brand_family` median baseline, a TF-IDF Ridge benchmark, and scikit-learn's `HistGradientBoostingRegressor`. The latter is a gradient-boosted-tree challenger, not LightGBM.
2. **Index fit** ("how have sold prices moved after adjusting for observed item mix?"): for each `brand_family` × `category_2` segment with at least 500 sales, fit log sold price on month **FE (fixed effects)**, relevant subcategory indicators, and Track A's title attributes using the full clean dataset. Rebase the adjusted index to **March 2025 = 100** and show a **July 2025 = 100** sensitivity view. Use 200 listing-level bootstrap refits for 95% intervals. February 2025 and October 2026 are partial months and do not drive the headline comparisons. One-off items prevent a repeat-sales index; unobserved condition and crawl timing remain limitations.

### Sourcing scorecard: descriptive, no extra model

- **Segment:** brand family × `category_2` (e.g. Chanel handbags) with at least 500 sales, matching the level of Track B's brand indices; brand × subcategory detail is in the same table (`data/processed/sell_metrics_segment.parquet`, notebook 06).
- **Price momentum (x-axis):** compare the mean adjusted log-price level in April–September 2026 with October 2025–March 2026, then subtract the corresponding category-wide change. Use `momentum_vs_category` for the scorecard; retain raw segment momentum and its bootstrap interval for context. Flag segments without sufficient monthly coverage or a clear direction, and show sensitivity to the February–April 2026 crawl window.
- **Sell speed (y-axis):** median DOM (or the share sold within 30 days). DOM is computed only for items listed Aug 2025 – May 2026, so every segment is measured on the same cohort window. Earlier IDs can't be dated, and later listings haven't had time to sell slowly. Sales dated in the broken window are excluded.
- **Also shown:** markdown share (color), volume (bubble size), YoY supply growth (table).

| | **Sells fast** | **Sells slow** |
|---|---|---|
| **Outpacing category** | **Source aggressively**: value and liquidity | **Source selectively**: hold price, accept longer sell time |
| **Lagging category** | **Volume play**: source only with low intake cost | **Deprioritize**: price to move, cut markdown exposure |

Segments without sufficient price-momentum coverage or a clear category-relative direction remain unclassified rather than being forced into a quadrant.

### Evaluation

| Piece | How we judge it | Baseline to beat | Metrics |
|---|---|---|---|
| Prediction fit | Time-based holdout: train ≤ Jun 2026, test Jul–Oct 2026 | Median price of the item's brand × subcategory | MAE in USD, median absolute percentage error, log-price RMSE (root mean squared error), and log-price R², overall and by category and price band |
| Index fit | Descriptive; no holdout | Naive monthly median price | 95% confidence bands; size of the composition effect (gap between hedonic and naive index) |
| Scorecard | No ground truth | — | Segment quadrants stable when built on two different time windows; inputs come from the validated pricing model |

---

## 5. Presentation outline (≈11 content slides, 90–120 s each)

1. Business question: TRR is supply-constrained; pricing and sourcing are the levers
2. The data and its quality issues
3. Exploration: what sells, who dominates, how fast
4. From titles to features
5. Model design: two fits, two jobs
6. Model performance vs baseline
7. Brand price indices: the Chanel case from the project brief at scale, and the composition effect
8. What in a title moves the price
9. Sourcing 2×2
10. Managerial implications
11. External data and stakeholders

---

## 6. Work split and timeline

| Track | Scope | Notebooks | Owner |
|---|---|---|---|
| **A. Features & sell metrics** | Brand cleaning, title features, DOM and markdown metrics | `03_title_features`, `06_sell_metrics` | Mark |
| **B. Pricing** | Prediction fit, index fit, brand indices, title-attribute effects | `04_hedonic_model`, `05_price_indices` | Sara |
| **C. Story & deck** | Leads exploration and data quality; scorecard; steps 6–8; owns the deck and rehearsal | `01_exploration`, `02_data_quality`, `07_sourcing_scorecard` | Cynthia |

**Dependencies:** everything needs the clean data from 02 (C, by 19 Nov). Track B needs title features from 03 (A, first version by 20 Nov). The scorecard needs the index fit (B) and sell metrics (A) by 25 Nov.

| Dates | Milestone |
|---|---|
| 17–19 Nov | Steps 1–2; `sales_clean.parquet` frozen 19 Nov |
| 17 Nov | Session 3 (forecasting, embeddings, product representation): mapped into §3 on 24 Nov |
| 20 Nov | Title features v1 |
| 20–24 Nov | Pricing model and indices (B); DOM and markdown metrics (A); exploration charts (C) |
| 24 Nov | Session 4 (Assignment 2 results, agentic commerce, ethics, mini-cases): mapped into §3. The deck has no Chanel case or price-index method, so §4's index design stands |
| 25–27 Nov | Scorecard; steps 5–8 |
| 28–30 Nov | Deck and rehearsal; everyone presents |
| 1 Dec | Submit slides + code before 1:00 pm; present |

### Parked (only if everything above is done by 27 Nov)

- **Volume forecast:** exponential smoothing on weekly category totals, scored against a naive baseline.
- **Sell-speed classifier:** predicts selling within 30 days. Needs careful cohort selection and leakage guards (design in v1 §3, commit `1e94094`).

---

## 7. Open questions

- [x] "Complete weeks only from July 2025" (course brief): **settled with our own results, not by asking.** The days exist, but crawl problems cluster before July 2025 (see §2), which is most likely what the brief means. We re-ran the analysis without Feb–Jun 2025:
  - **Not affected by design:** days on market (items listed from Aug 2025), YoY supply growth (1 Aug – 17 Oct windows), scorecard price momentum (Oct 2025 onward).
  - **Not affected in practice:** pricing accuracy on the Jul–Oct 2026 holdout (log R² 0.751 without vs 0.746 with; title features, `brand_family`, notebook 04 settings).
  - **Affected:** the model's overall price trend, +4.0% a year with Feb–Jun 2025 and −1.1% without. With 20 months of data a trend can't be separated from seasonality (Feb–Mar is the cheapest period in both years).
  - **So:** keep all data; don't claim an overall price trend; compare brands and categories instead; Track B shows brand indices from both a March 2025 and a July 2025 base. This makes a data-evaluation slide.
- [x] Is `date` the sale date or the crawl date? **The crawl date:** the day the crawler recorded the item as sold. On normal days it is close to the sale date. On abnormal days rows are shifted by a few days, or sales from weeks earlier are backfilled onto one day. Daily counts are unreliable there; weekly totals are usable and monthly totals nearly exact. Evidence in [`DATA_QUALITY.md`](DATA_QUALITY.md).
- [x] Does Session 3 or 4 teach a method the professor clearly expects? **No single required method.** Session 3 is mostly forecasting (**ARIMA**, autoregressive integrated moving average models; Prophet; naive baselines; **WAPE**, weighted absolute percentage error, and **MASE**, mean absolute scaled error) and embeddings; Session 4 covers Assignment 2 results, agentic commerce, ethics and mini-cases ("one chart and one method from the course", S4 p57). Our methods map to them in §3. The parked volume forecast stays parked; if time allows, a weekly seasonal-naive vs exponential-smoothing comparison would apply S3 p13 directly.
- [x] Track owners: A Mark, B Sara, C Cynthia.

## 8. Decision log

| Date | Decision |
|---|---|
| 15 Nov 2026 | Direction: hedonic pricing + sourcing scorecard (assortment challenge) |
| 15 Nov 2026 | Event study of brand price increases dropped as out of scope |
| 15 Nov 2026 | Python; raw data and course PDFs kept out of git; private GitHub repo |
| 15 Nov 2026 | Pricing model split into a prediction fit (time trend, holdout-scored) and an index fit (month dummies, all data) |
| 15 Nov 2026 | Broken-window boundaries defined by a rule, applied in notebook 02 |
| 17 Nov 2026 | **v2 (lean):** sell-speed classifier and volume forecast parked; DOM and markdowns kept as descriptive metrics; scorecard shown as a 2×2; one track owns the deck and steps 6–8; notebooks renumbered 01–07 |
| 17 Nov 2026 | Cleaning order: drop missing/zero price and missing title first, then keep the earliest occurrence of each `listing_id` (same as Track B). 3,200,268 clean rows |
| 17 Nov 2026 | Broken window fixed at 18 Feb – 3 Apr 2026. Reference level is the median of the 28 surrounding days (day itself and missing days excluded); clusters touching Feb–Apr are kept whole. Stored in `data/interim/broken_window.json` and `config.BROKEN_WINDOW` |
| 17 Nov 2026 | `date` treated as the crawl date: volume analysed weekly or monthly, never daily; 34 isolated abnormal days flagged (`is_isolated_abnormal_day`), not dropped |
| 17 Nov 2026 | `brand_clean` uses Track B's rule (generic words → `unbranded`, missing → `unknown`); brand recovery from titles left to Track A (notebook 03) |
| 24 Nov 2026 | Track A: missing brands recovered from the URL slug (60,555 rows; 99.1% exact on rows with a known brand); `brand_family` rolls 965 sub-line, collaboration and parsing variants up to the parent brand. Use `brand_family` for brand-level work. Jewelry with no brand anywhere is `unbranded` |
| 24 Nov 2026 | Track A title features delivered as `data/processed/title_features.parquet` (one row per `listing_id`, readable columns plus 132 `tf_` 0/1 and numeric columns for `HedonicOLS(feature_cols=...)`); recovered brand named `brand_recovered` so the clean table's `brand_clean` stays as Track C wrote it |
| 24 Nov 2026 | Scorecard segments are brand family × `category_2` with ≥ 500 sales (was brand × subcategory), to match the brand indices; sell metrics in `sell_metrics_segment.parquet` at both levels |
| 24 Nov 2026 | Course-concept references in §3 updated to the Session 3–4 slides with page numbers. Neither deck contains the Chanel handbag case or a price-index method; the case is kept as framing from the project brief (S1 p100) |
| 24 Nov 2026 | "Complete weeks only from July 2025" settled by a robustness check instead of asking the professor: all data kept; no overall price-trend claim (+4.0%/yr with Feb–Jun 2025, −1.1%/yr without); brand indices shown from March and July 2025 bases |
| 26 Nov 2026 | Track B uses Track A's title features and `brand_family` in the prediction fit, with a like-for-like median baseline; the tree challenger is scikit-learn's `HistGradientBoostingRegressor`, not LightGBM. The index fit covers eligible `brand_family` × `category_2` segments, uses March 2025 as its main base, and passes category-relative six-month momentum to Track C. |
| 27 Nov 2026 | Title-feature fixes after an end-to-end review: "Lace-Up" no longer counts as lace, "Monogram" with a leather word is leather, Goyard "St.Louis" is matched (new `tf_model_goyard_st_louis`, 133 `tf_` columns), and model numbers (Re-Edition 2005, Jackie 1961, Gucci 1973…) are no longer read as years. Full rerun: holdout log R² 0.746 and MAE $269 unchanged, vs-category momentum moves by at most 0.5 points, no scorecard segment changes quadrant |
| 30 Nov 2026 | Hermès Kelly jewelry gets its own model label (`tf_model_hermes_kelly_jewelry`, 134 `tf_` columns). It had shared `hermes_kelly` with Kelly bags, so bags and bracelets got one price ratio (3.3×), and the Hermès handle-bag baseline absorbed the gap. Rerun of 03, 04, 05 and 07: Kelly bag 7.9×, Kelly jewelry 1.13×, Birkin 9.6× (was 5.5×); holdout log R² 0.746, MAE $267 (was $269); category-relative price momentum moves by less than 0.01 percentage points, and four borderline segments cross the scorecard classification threshold (274 classified, down from 276) |
