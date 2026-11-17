# Project Proposal: Pricing & Sourcing Engine for The RealReal

**Course:** Retail Analytics (UCLA Anderson, Fall 2026) · **Team:** 3 · **Due:** Tue 1 Dec 2026, 1:00 pm (slides + code submitted before class)
**Status:** Approved direction, 15 Nov 2026. Living document: update the decision log at the bottom when something changes.

---

## 1. The business question

The RealReal (TRR) is a luxury consignment marketplace. Unlike a classic retailer, TRR does not buy inventory. **Its binding constraint is supply** (consignors sending items in), and its main levers are **what to source** and **how to price it**. We act as TRR data scientists and answer three questions:

1. **Pricing:** what is a given item worth, and what in its title moves the price? → *hedonic price model* and *brand price indices*.
2. **Volume:** how much will we sell next quarter, by category and top brand? → *supply/volume forecast*.
3. **Sourcing:** which brand × subcategory segments should the sales team chase, price lower, or deprioritize? → *sourcing scorecard* that combines (1), (2), sell speed and markdown intensity.

Course challenge addressed: **assortment structure optimization** (for a marketplace, assortment is set by sourcing) supported by **sales predictions**.

---

## 2. The data at a glance

Source: Grips Intelligence web-crawl estimates of TRR sold listings. Three parquet files, 3,235,839 rows, 11 columns, 10 Feb 2025 – 17 Oct 2026. Full column list in [`data_dictionary.md`](data_dictionary.md).

| Fact | Value |
|---|---|
| Rows / unique listings | 3,235,839 / 3,200,762 |
| Categories | Women's shoes 52%, handbags 31%, jewelry 17% |
| Brands (`brand_slug`) | 7,342 values; top 20 brands = 46% of sales |
| Price | median $230, mean $587, max $375,000 |
| `units` | always 1 → a transaction log, not a sales panel |

### Signals we found in exploratory checks (to be confirmed in notebook 01)

- **Listing date can be recovered.** `listing_id` is assigned in time order, so it tells us roughly when an item was listed. That gives an estimated **DOM (days on market**, listing → sale) for ~89% of sales. Median ≈ 49 days (handbags 38, shoes 54). Coach and Longchamp bags ≈ 26 days; Hermès and Chanel 52–57.
- **Markdowns can be spotted.** ~28% of prices end in .25 / .50 / .75 (e.g. $232.50 = 75% of $310), the footprint of a percentage discount on a round list price. Share jumps from 18% (sold within 30 days) to 39% (after 30 days), and rose from 21% (mid-2025) to 38% (Aug 2026).
- **Chanel case at scale.** Median Classic Medium Double Flap rose from ~$5,035 (Feb 2025) to ~$5,900–6,070 (late 2026), roughly +15–20%.
- **Supply is shifting.** Aug–mid-Oct, **YoY (year-over-year)**: Coach +48%, Hermès +16%, Celine +12%, Fendi −18%, Louboutin −12%; handbags −5%, shoes +3%.

### Known data-quality issues (handled in notebook 02)

| Issue | Size | Planned treatment |
|---|---|---|
| Duplicate `listing_id` | 34,956 listings appear twice (~35k extra rows), almost all from 2 and 6 Mar 2026 | Keep first occurrence |
| Broken window Feb–Apr 2026 | 18 missing days (mostly 21–26 Feb, 18–27 Mar); spike days of 31–36k rows vs ~5k normal (2 Mar, 6 Mar, 25 Mar) | Flag `in_broken_window`; exclude from volume models and forecast scoring; keep for pricing after dedupe. Boundaries set by a rule, not by eye (see *Broken-window rule* below) |
| Course brief says "complete weeks only from July 2025" | Our check: days before July 2025 are complete except 23 Apr 2025 | **Ask the professor** what was meant |
| Monday volume ≈ 25% above other days | Crawl timing artefact | Analyse volume weekly, not daily |
| Generic words in `brand_slug` | "ring" 12.6k, "earrings" 12.6k, "necklace" 9.4k, also "bracelet", "pendant" | Map to `unbranded`; recover brand from title where possible |
| Missing brand | 6.6% of rows, mostly jewelry | Recover from title (e.g. "Chanel Vintage 1984… Necklace") |
| Price = 0 | 408 rows | Drop from pricing models |
| Very high prices | 299 items > $50k (croc Birkins, diamonds) | Real luxury tail: keep, model log price, check influence |
| Titles lack condition grade and shoe size | — | Note as limitation; condition is an external-data ask |

### Broken-window rule

A day is **abnormal** if it is missing, or if its row count (after dedupe) is below 50% or above 200% of the rolling 28-day median of the surrounding days. The broken window runs from the first to the last abnormal day in Feb–Apr 2026, merging abnormal days fewer than 7 days apart. The provisional window in `src/trr/config.py` (18 Feb – 4 Apr 2026) is a placeholder. Notebook 02 applies the rule, overwrites the constant, and plots daily volume with the window shaded so the choice is visible in the deck. Isolated abnormal days outside this window (23 Apr 2025, 6 Aug 2025, 7 Jul 2026) are flagged but don't break weekly series. Their weeks are scaled up by 7 ÷ observed days.

### Keeping the numbers current

The figures in this section come from quick checks on the raw data. Notebook 01 recomputes them on the deduplicated data. Its owner then updates this section and notes the change in the decision log, so the deck, proposal and notebooks always quote the same numbers.

---

## 3. Plan by deliverable (assignment steps 1–8)

| Step | What we do | Course concepts applied |
|---|---|---|
| **1. Exploration** | Volume, revenue and price by category, brand and time. Brand concentration using **HHI (Herfindahl-Hirschman Index**, how concentrated sales are among a few brands). Day-of-week pattern. DOM and markdown distributions. | Five data families; transaction log vs panel (S1). Seasonality checks (S2 p14) |
| **2. Data quality** | Dedupe, broken-window flag, brand cleaning, price filters, sale-date vs crawl-date check. Output `data/interim/sales_clean.parquet`. | Assignment 1 data-quality template; crawl-data caveats (S1) |
| **3–4a. Hedonic price model** | Extract features from titles: brand, model (Classic Flap, Birkin, Neverfull…), material, size word, vintage, "w/ Tags", year. Two fits of the same feature set, for two jobs (see *Two fits, two jobs* below): a **prediction model** (features + linear time trend) scored on a time-based holdout, and an **index model** (features + month **FE (fixed effects**, one dummy per month)) fit on all clean data. Baseline: **OLS (ordinary least squares)** on log price. Challenger: **TF-IDF (term frequency–inverse document frequency**, word-importance weights) or embeddings + gradient boosting (LightGBM). | Attribute-sourcing playbook: **NER (named entity recognition)**, **LLMs (large language models)** (S2 p73). "Four questions, four tools": prediction (S2 p75). Product representation (S3). ML (S4) |
| **3–4b. Supply/volume forecast** | Weekly items sold and **GMV (gross merchandise value**, total dollar sales) by category and top ~15 brands. Ladder: naive (last week, 4-week mean) → **ETS (exponential smoothing**, weights recent weeks most) → optional pooled LightGBM with lags and week-of-year/holiday features. | Sales predictions challenge; predictive methods (S3) |
| **3–4c. Sell-speed classifier** | Predict whether an item sells within 30 days of listing, from brand, subcategory, title features and its hedonic predicted value (see *Sell-speed classifier design* below). | Predictive methods, classification (S3). "Four questions, four tools": prediction (S2 p75) |
| **3–4d. Sourcing scorecard** | For each brand × subcategory: hedonic price trend (3–4a), predicted fast-seller share (3–4c), markdown share, past YoY growth, forecast growth (3–4b), and volume. Rank and cluster with k-means into "acquire aggressively / price lower / deprioritize". | Assortment metrics: width, depth, SKU productivity, category share (S2 p65). k-means clustering (S2 p102) |
| **5. Results & visuals** | Brand price indices from the month dummies. Hedonic vs naive median index to show the **composition effect** (mix shifts distorting averages). Title words that move price. Forecast vs actuals. Scorecard chart. | Composition effects (S2 p30). Chanel case at scale (S4) |
| **6. Managerial implications** | Price guidance for consignors; where to send sales reps; markdown policy (rising discounts erode take rate and consignor trust); warehouse/authentication capacity from the forecast. | "Who should care and why"; "moving the needle ≥ statistical significance" (S1 p9) |
| **7. External data** | Brand retail list prices and price increases; Google Trends / social interest; competitor resale prices (Fashionphile, Rebag, Vestiaire Collective, eBay); TRR internal list prices, markdown history, condition grades, consignor IDs, page views; macro and wealth indicators (equity markets, exchange rates). | Five data families: interest and external data (S1) |
| **8. Stakeholders** | TRR pricing, merchandising and supply-acquisition teams; consignors; buyers; luxury brands (resale value as brand strength, e.g. Fendi ↓ vs Hermès ↑); operations (capacity); investors (TRR is listed). | Six-stakeholder framework (S1 p14–29) |

### Model evaluation

| Model | Split | Baseline to beat | Metrics |
|---|---|---|---|
| Hedonic price (prediction fit) | Train ≤ Jun 2026, test Jul–Oct 2026 (time-based holdout) | Median price of the item's brand × subcategory | R² and **RMSE (root mean squared error)** on log price; **MAPE (mean absolute percentage error)** in dollars; reported by category |
| Hedonic price (index fit) | All clean data; no holdout (it describes, it doesn't predict) | Naive monthly median price | Index stability (95% confidence bands); size of the composition effect (hedonic vs naive index gap) |
| Sell-speed classifier | Train on items listed Aug – Dec 2025, test on items listed 5 Apr – 15 May 2026 (skips cohorts listed during the broken window) | Share of fast sellers in the item's brand × subcategory | **AUC (area under the ROC curve**, how well it ranks fast vs slow sellers; 0.5 = coin flip); log loss; calibration plot |
| Forecast | Hold out last 10–12 weeks (Aug–Oct 2026); rolling-origin if time allows | Naive: last week; mean of last 4 weeks | **WAPE (weighted absolute percentage error**, total absolute error ÷ total actuals); **MASE (mean absolute scaled error**, error vs naive forecast; < 1 beats naive) |
| Scorecard | Combines the models above; no direct ground truth | — | Segment ranks stable when built on two different time windows (rank correlation); every input column is itself a validated model output |

### Two fits, two jobs (pricing model design)

Month dummies can't be estimated for months the model has never seen, so one model can't both be tested on future months and produce month-by-month indices. We fit the same title features twice:

1. **Prediction fit** (answers "what is this item worth?"): log price ~ title features + brand × subcategory + linear time trend. Trained on data up to June 2026 and scored on July–October 2026. The trend carries the price level forward into unseen months. This is the number we quote for model performance, and the model TRR would use to suggest a price to a consignor.
2. **Index fit** (answers "how have prices moved, holding the item constant?"): log price ~ title features + brand × subcategory + month dummies, fit on all clean data. Each month's coefficient, exponentiated and set to 100 in Feb 2025, is the **hedonic price index**. Brand indices come from the same model fit separately for the top brands (Chanel, Hermès, Louis Vuitton, Gucci, …) or with brand × month terms. Item sales are one-offs, so a repeat-sales index isn't possible.

The challenger (gradient boosting) only competes on the prediction fit. The index fit stays as OLS because its coefficients must be interpretable.

### Sell-speed classifier design

- **Target:** `fast_seller` = sold within 30 days of listing (DOM ≤ 30). 30 days is where the markdown share jumps (§2).
- **Population and the selection problem:** we only see items that *sold*. So the model estimates P(sells within 30 days | it sells), not P(sells at all). We state this as a limitation. To avoid biased cohorts we keep only listings with an estimated list date of Aug – Dec 2025 (train) or 5 Apr – 15 May 2026 (test):
  - Listings before Aug 2025 are dropped: many can't be dated (their IDs predate the data).
  - Listings after mid-May 2026 are dropped: they haven't had time to sell slowly, so they'd over-represent fast sellers. The 90th percentile DOM is ~150 days, and mid-May + 150 days fits before the data ends (17 Oct 2026).
  - Listings from Jan – early Apr 2026 are dropped: their first 30 days overlap the broken window, where sale dates (and so DOM) are unreliable.
  - Sales *dated* inside the broken window are excluded everywhere. Those slow sellers are lost from the train cohorts, which we note as a small bias.
- **Features:** brand, subcategory, title features (track A), and the hedonic *predicted* value of the item (track B).
- **Leakage guard:** we exclude the realized sale price and the markdown flag. Markdowns happen *because* an item didn't sell fast, so including them would leak the answer.
- **Models:** logistic regression (interpretable) vs LightGBM.

### Framing point for the forecast

This is a log of items *sold*, and TRR can only sell what consignors send in. Sold volume ≈ consignor supply × sell speed, so forecasting it is mostly forecasting **supply intake**. With ~20 months of data (year-end seen once) and a 2-month hole, a complex model may barely beat naive. That is an acceptable finding: plan capacity on run rate and put modeling effort into pricing.

---

## 4. Work split and timeline

Three parallel tracks after shared cleaning, roughly equal in load. Owners to be assigned once teammates join.

| Track | Scope | Notebooks | Owner |
|---|---|---|---|
| **A. Text & markdowns** | Brand cleaning, model and attribute extraction from titles; markdown detection and trends; leads the scorecard join | `03_title_features`, `06_markdowns`, lead on `09_sourcing_scorecard` | TBD |
| **B. Pricing** | Hedonic prediction and index fits, price indices, title-word effects | `04_hedonic_model`, `05_price_indices` | TBD |
| **C. Sell speed & volume** | DOM estimate, sell-speed classifier, forecast | `07_sell_speed`, `08_forecast` | TBD |
| **All** | Exploration, data quality, scorecard, steps 6–8 | `01`, `02`, `09` | Everyone |

**Dependencies:** tracks B and C need track A's title features (03), so A ships a first version by 20 Nov and refines after. The sell-speed classifier (07) needs track B's predicted values (04), so B ships a first prediction fit by 22 Nov. The forecast (08) needs only the clean data and can start immediately.

| Dates | Milestone |
|---|---|
| 15–18 Nov | Steps 1–2: exploration and cleaning; `sales_clean.parquet` frozen |
| 17 Nov | Session 3 (product representation, predictive methods): fold methods into tracks A–C |
| 19–24 Nov | Tracks A, B, C in parallel |
| 20 Nov | Track A: first version of title features (unblocks B and C) |
| 22 Nov | Track B: first prediction fit (unblocks the sell-speed classifier) |
| 24 Nov | Session 4 (ML, ethics, Chanel case): align index method with the case |
| 25–27 Nov | Scorecard; steps 5–8 |
| 28–30 Nov | Deck and rehearsal (10–13 content slides, everyone presents) |
| 1 Dec | Submit slides + code before 1:00 pm; present |

---

## 5. Open questions

- [ ] What did the professor mean by "complete weeks only from July 2025"?
- [ ] Is `date` the sale date or the crawl date? (Backfill spikes suggest crawl date on some days.)
- [ ] Session 3 and 4 slides: add methods to the concept map when released.
- [ ] Teammate GitHub handles and track owners.

## 6. Decision log

| Date | Decision |
|---|---|
| 15 Nov 2026 | Direction: hedonic pricing + sourcing scorecard (assortment), with a supply/volume forecast feeding the scorecard |
| 15 Nov 2026 | Event study of brand price increases dropped as out of scope |
| 15 Nov 2026 | Python; raw data and course PDFs kept out of git; private GitHub repo |
| 15 Nov 2026 | Slides deferred until steps 1–8 are done |
| 15 Nov 2026 | Pricing model split into a prediction fit (time trend, holdout-scored) and an index fit (month dummies, all data), because month dummies can't be estimated for unseen months |
| 15 Nov 2026 | Sell-speed classifier (sold within 30 days) promoted from optional to core, so the scorecard rests on validated models; sale price and markdown flag excluded as leakage |
| 15 Nov 2026 | Tracks rebalanced: markdowns moved from C to A; A leads the scorecard; notebooks renumbered 01–09 |
| 15 Nov 2026 | Broken-window boundaries defined by a rule (missing or < 50% / > 200% of the rolling 28-day median), applied in notebook 02 |
| 17 Nov 2026 | Track B first runnable implementation: notebook 04 uses a deterministic 1-in-8 listing sample, TF-IDF plus brand/category and linear time-trend Ridge, tested against brand × category medians on the future holdout; notebook 05 fits separate regularized month-effect models for four brands. Both fall back to raw parquet while shared cleaning/title-feature notebooks are pending. Results remain estimates for sold listings only. |
