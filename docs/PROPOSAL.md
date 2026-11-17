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
| Rows / unique listings | 3,235,839 / 3,200,762 |
| Categories | Women's shoes 52%, handbags 31%, jewelry 17% |
| Brands (`brand_slug`) | 7,342 values; top 20 brands = 46% of sales |
| Price | median $230, mean $587, max $375,000 |
| `units` | always 1 → a transaction log, not a sales panel |

### Signals from exploratory checks (to be confirmed in notebook 01)

- **Listing date can be recovered.** `listing_id` is assigned in time order, so it tells us roughly when an item was listed. That gives an estimated **DOM (days on market**, listing → sale) for ~89% of sales. Median ≈ 49 days (handbags 38, shoes 54). Coach and Longchamp bags ≈ 26 days; Hermès and Chanel 52–57.
- **Markdowns can be spotted.** ~28% of prices end in .25 / .50 / .75 (e.g. $232.50 = 75% of $310), the footprint of a percentage discount on a round list price. Share jumps from 18% (sold within 30 days) to 39% (after 30 days), and rose from 21% (mid-2025) to 38% (Aug 2026).
- **Chanel case at scale.** Median Classic Medium Double Flap rose from ~$5,035 (Feb 2025) to ~$5,900–6,070 (late 2026), roughly +15–20%.
- **Supply is shifting.** Aug–mid-Oct, **YoY (year-over-year)**: Coach +48%, Hermès +16%, Celine +12%, Fendi −18%, Louboutin −12%; handbags −5%, shoes +3%.

### Known data-quality issues (handled in notebook 02)

| Issue | Size | Planned treatment |
|---|---|---|
| Duplicate `listing_id` | 34,956 listings appear twice (~35k extra rows), almost all from 2 and 6 Mar 2026 | Keep first occurrence |
| Broken window Feb–Apr 2026 | 18 missing days (mostly 21–26 Feb, 18–27 Mar); spike days of 31–36k rows vs ~5k normal (2, 6, 25 Mar) | Flag `in_broken_window` by rule (below); exclude from volume and DOM metrics; keep for pricing after dedupe |
| Course brief says "complete weeks only from July 2025" | Our check: days before July 2025 are complete except 23 Apr 2025 | **Ask the professor** what was meant |
| Monday volume ≈ 25% above other days | Crawl timing artefact | Analyse volume weekly, not daily |
| Generic words in `brand_slug` | "ring" 12.6k, "earrings" 12.6k, "necklace" 9.4k, also "bracelet", "pendant" | Map to `unbranded`; recover brand from title where possible |
| Missing brand | 6.6% of rows, mostly jewelry | Recover from title (e.g. "Chanel Vintage 1984… Necklace") |
| Price = 0 | 408 rows | Drop from pricing |
| Very high prices | 299 items > $50k (croc Birkins, diamonds) | Real luxury tail: keep, model log price, check influence |
| Titles lack condition grade and shoe size | — | Limitation; condition is an external-data ask |

**Broken-window rule.** A day is abnormal if it is missing, or if its deduplicated row count is below 50% or above 200% of the rolling 28-day median. The window runs from the first to the last abnormal day in Feb–Apr 2026, merging abnormal days fewer than 7 days apart. Notebook 02 applies the rule, updates `BROKEN_WINDOW` in `src/trr/config.py` (provisionally 18 Feb – 4 Apr 2026), and plots daily volume with the window shaded.

**Keeping numbers current.** The figures above come from quick checks on raw data. Notebook 01 recomputes them on the deduplicated data, and its owner updates this section.

---

## 3. Plan by deliverable (assignment steps 1–8)

| Step | What we do | Course concepts applied |
|---|---|---|
| **1. Exploration** | Volume, revenue and price by category, brand and time. Brand concentration using **HHI (Herfindahl-Hirschman Index**, how concentrated sales are among a few brands). Weekly pattern. DOM and markdown distributions. | Five data families; transaction log vs panel (S1). Seasonality checks (S2 p14) |
| **2. Data quality** | Dedupe, broken-window flag, brand cleaning, price filters, sale-date vs crawl-date check. Output `data/interim/sales_clean.parquet`. | Assignment 1 data-quality template; crawl-data caveats (S1) |
| **3–4a. Title features** | Keyword dictionaries for the top brands' models (Classic Flap, Birkin, Neverfull, Marmont…), materials, size words, "Vintage", "w/ Tags", year; plus **TF-IDF (term frequency–inverse document frequency**, word-importance weights) on the full title. | Attribute-sourcing playbook (S2 p73). Product representation (S3) |
| **3–4b. Hedonic price model** | Same features, two fits (see §4): a **prediction fit** scored on future months, and an **index fit** that produces brand price indices. Baseline **OLS (ordinary least squares)** on log price vs a LightGBM gradient-boosting challenger. | "Four questions, four tools": prediction (S2 p75). Predictive methods (S3). ML (S4) |
| **3–4c. Sourcing scorecard** | For each brand × subcategory segment: price momentum (from the index fit), median DOM, markdown share, YoY supply growth, volume. Shown as a 2×2 (price momentum × sell speed). Optional k-means clustering on the same metrics. | Assortment metrics: SKU productivity, category share, depth (S2 p65). k-means (S2 p102) |
| **5. Results & visuals** | Brand price indices (Chanel, Hermès, Louis Vuitton, Gucci…). Hedonic vs naive median index to show the **composition effect** (mix shifts distorting averages). Title attributes that move price. Model performance vs baseline. Sourcing 2×2. | Composition effects (S2 p30). Chanel case at scale (S4) |
| **6. Managerial implications** | Price guidance for consignors; where to send sales reps (which segments to chase); markdown policy (rising discounts erode take rate and consignor trust); which brands are gaining or losing resale value. | "Who should care and why"; "moving the needle ≥ statistical significance" (S1 p9) |
| **7. External data** | Brand retail list prices; Google Trends / social interest; competitor resale prices (Fashionphile, Rebag, Vestiaire Collective, eBay); TRR internal list prices, markdown history, condition grades, unsold inventory, page views; macro and wealth indicators. | Five data families: interest and external data (S1) |
| **8. Stakeholders** | TRR pricing, merchandising and supply-acquisition teams; consignors; buyers; luxury brands (resale value as brand strength, e.g. Fendi ↓ vs Hermès ↑); investors (TRR is listed). | Six-stakeholder framework (S1 p14–29) |

---

## 4. Model design

### Hedonic price model: two fits, two jobs

Month dummies can't be estimated for months the model hasn't seen, so one model can't both be tested on future months and produce month-by-month indices. We fit the same features twice:

1. **Prediction fit** ("what is this item worth?"): log price ~ title features + brand × subcategory + linear time trend. Trained on data up to Jun 2026 and scored on Jul–Oct 2026. This gives the model-performance numbers, and is the tool TRR would use to suggest a price to a consignor. OLS vs LightGBM compete here.
2. **Index fit** ("how have prices moved, holding the item constant?"): log price ~ title features + brand × subcategory + month **FE (fixed effects**, one dummy per month), fit on all clean data with OLS so coefficients stay interpretable. Each month's coefficient, exponentiated and set to 100 in Feb 2025, is the **hedonic price index**. Brand indices come from fitting it separately for the top ~10 brands. Item sales are one-offs, so a repeat-sales index isn't possible.

### Sourcing scorecard: descriptive, no extra model

- **Segment:** brand × subcategory with at least 500 sales (keeps rankings stable).
- **Price momentum (x-axis):** change in the segment's hedonic index, last 6 months vs the 6 months before.
- **Sell speed (y-axis):** median DOM. DOM is computed only for items listed Aug 2025 – May 2026, so every segment is measured on the same cohort window. Earlier IDs can't be dated, and later listings haven't had time to sell slowly. Sales dated in the broken window are excluded.
- **Also shown:** markdown share (color), volume (bubble size), YoY supply growth (table).

| | **Sells fast** | **Sells slow** |
|---|---|---|
| **Price rising** | **Source aggressively**: value and liquidity | **Source selectively**: hold price, accept longer sell time |
| **Price flat / falling** | **Volume play**: source only with low intake cost | **Deprioritize**: price to move, cut markdown exposure |

### Evaluation

| Piece | How we judge it | Baseline to beat | Metrics |
|---|---|---|---|
| Prediction fit | Time-based holdout: train ≤ Jun 2026, test Jul–Oct 2026 | Median price of the item's brand × subcategory | R² and **RMSE (root mean squared error)** on log price; **MAPE (mean absolute percentage error)** in dollars; by category |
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
7. Brand price indices: the Chanel case at scale, and the composition effect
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
| 17 Nov | Session 3 (product representation, predictive methods): check for methods to fold in |
| 20 Nov | Title features v1 |
| 20–24 Nov | Pricing model and indices (B); DOM and markdown metrics (A); exploration charts (C) |
| 24 Nov | Session 4 (ML, ethics, Chanel case): align the index method with the case |
| 25–27 Nov | Scorecard; steps 5–8 |
| 28–30 Nov | Deck and rehearsal; everyone presents |
| 1 Dec | Submit slides + code before 1:00 pm; present |

### Parked (only if everything above is done by 27 Nov)

- **Volume forecast:** exponential smoothing on weekly category totals, scored against a naive baseline.
- **Sell-speed classifier:** predicts selling within 30 days. Needs careful cohort selection and leakage guards (design in v1 §3, commit `1e94094`).

---

## 7. Open questions

- [ ] What did the professor mean by "complete weeks only from July 2025"?
- [ ] Is `date` the sale date or the crawl date? (Backfill spikes suggest crawl date on some days.)
- [ ] Does Session 3 or 4 teach a method the professor clearly expects (e.g. a forecasting method)? If so, revisit the parked list.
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
