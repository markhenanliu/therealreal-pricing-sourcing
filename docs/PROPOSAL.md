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
| Broken window Feb–Apr 2026 | 18 missing days (mostly 21–26 Feb, 18–27 Mar); spike days of 31–36k rows vs ~5k normal (2 Mar, 6 Mar, 25 Mar) | Flag `in_broken_window`; exclude from volume models and forecast scoring; keep for pricing after dedupe |
| Course brief says "complete weeks only from July 2025" | Our check: days before July 2025 are complete except 23 Apr 2025 | **Ask the professor** what was meant |
| Monday volume ≈ 25% above other days | Crawl timing artefact | Analyse volume weekly, not daily |
| Generic words in `brand_slug` | "ring" 12.6k, "earrings" 12.6k, "necklace" 9.4k, also "bracelet", "pendant" | Map to `unbranded`; recover brand from title where possible |
| Missing brand | 6.6% of rows, mostly jewelry | Recover from title (e.g. "Chanel Vintage 1984… Necklace") |
| Price = 0 | 408 rows | Drop from pricing models |
| Very high prices | 299 items > $50k (croc Birkins, diamonds) | Real luxury tail: keep, model log price, check influence |
| Titles lack condition grade and shoe size | — | Note as limitation; condition is an external-data ask |

---

## 3. Plan by deliverable (assignment steps 1–8)

| Step | What we do | Course concepts applied |
|---|---|---|
| **1. Exploration** | Volume, revenue and price by category, brand and time. Brand concentration using **HHI (Herfindahl-Hirschman Index**, how concentrated sales are among a few brands). Day-of-week pattern. DOM and markdown distributions. | Five data families; transaction log vs panel (S1). Seasonality checks (S2 p14) |
| **2. Data quality** | Dedupe, broken-window flag, brand cleaning, price filters, sale-date vs crawl-date check. Output `data/interim/sales_clean.parquet`. | Assignment 1 data-quality template; crawl-data caveats (S1) |
| **3–4a. Hedonic price model** | Extract features from titles: brand, model (Classic Flap, Birkin, Neverfull…), material, size word, vintage, "w/ Tags", year. Baseline: **OLS (ordinary least squares)** of log price on features + month **FE (fixed effects**, one dummy per month). Challenger: **TF-IDF (term frequency–inverse document frequency**, word-importance weights) or embeddings + gradient boosting (LightGBM). | Attribute-sourcing playbook: **NER (named entity recognition)**, **LLMs (large language models)** (S2 p73). "Four questions, four tools": prediction (S2 p75). Product representation (S3). ML (S4) |
| **3–4b. Supply/volume forecast** | Weekly items sold and **GMV (gross merchandise value**, total dollar sales) by category and top ~15 brands. Ladder: naive (last week, 4-week mean) → **ETS (exponential smoothing**, weights recent weeks most) → optional pooled LightGBM with lags and week-of-year/holiday features. | Sales predictions challenge; predictive methods (S3) |
| **3–4c. Sourcing scorecard** | For each brand × subcategory: hedonic price trend, median DOM, markdown share, past YoY growth, forecast growth. Rank and cluster into "acquire aggressively / price lower / deprioritize". Optional: model of selling within 30 days. | Assortment metrics: width, depth, SKU productivity, category share (S2 p65). k-means clustering (S2 p102) |
| **5. Results & visuals** | Brand price indices from the month dummies. Hedonic vs naive median index to show the **composition effect** (mix shifts distorting averages). Title words that move price. Forecast vs actuals. Scorecard chart. | Composition effects (S2 p30). Chanel case at scale (S4) |
| **6. Managerial implications** | Price guidance for consignors; where to send sales reps; markdown policy (rising discounts erode take rate and consignor trust); warehouse/authentication capacity from the forecast. | "Who should care and why"; "moving the needle ≥ statistical significance" (S1 p9) |
| **7. External data** | Brand retail list prices and price increases; Google Trends / social interest; competitor resale prices (Fashionphile, Rebag, Vestiaire Collective, eBay); TRR internal list prices, markdown history, condition grades, consignor IDs, page views; macro and wealth indicators (equity markets, exchange rates). | Five data families: interest and external data (S1) |
| **8. Stakeholders** | TRR pricing, merchandising and supply-acquisition teams; consignors; buyers; luxury brands (resale value as brand strength, e.g. Fendi ↓ vs Hermès ↑); operations (capacity); investors (TRR is listed). | Six-stakeholder framework (S1 p14–29) |

### Model evaluation

| Model | Split | Metrics |
|---|---|---|
| Hedonic price | Train on months up to Jun 2026, test on Jul–Oct 2026 (time-based holdout) | R² and **RMSE (root mean squared error)** on log price; **MAPE (mean absolute percentage error)** in dollars; by category |
| Forecast | Hold out last 10–12 weeks (Aug–Oct 2026); rolling-origin if time allows | **WAPE (weighted absolute percentage error**, total absolute error ÷ total actuals); **MASE (mean absolute scaled error**, error vs naive forecast; < 1 beats naive) |
| Scorecard | No ground truth; sanity checks | Stability across time windows; agreement with DOM and markdown patterns |

### Framing point for the forecast

This is a log of items *sold*, and TRR can only sell what consignors send in. Sold volume ≈ consignor supply × sell speed, so forecasting it is mostly forecasting **supply intake**. With ~20 months of data (year-end seen once) and a 2-month hole, a complex model may barely beat naive. That is an acceptable finding: plan capacity on run rate and put modeling effort into pricing.

---

## 4. Work split and timeline

Three parallel tracks after shared cleaning. Owners to be assigned once teammates join.

| Track | Scope | Notebooks | Owner |
|---|---|---|---|
| **A. Text features** | Brand cleaning, model and attribute extraction from titles | `03_title_features` | TBD |
| **B. Pricing** | Hedonic model, price indices, title-word effects | `04_hedonic_model`, `05_price_indices` | TBD |
| **C. Volume & sell speed** | DOM, markdown metrics, forecast | `06_dom_markdowns`, `07_forecast` | TBD |
| **All** | Exploration, data quality, scorecard, steps 6–8 | `01`, `02`, `08_sourcing_scorecard` | Everyone |

| Dates | Milestone |
|---|---|
| 15–18 Nov | Steps 1–2: exploration and cleaning; `sales_clean.parquet` frozen |
| 17 Nov | Session 3 (product representation, predictive methods): fold methods into tracks A–C |
| 19–24 Nov | Tracks A, B, C in parallel |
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
