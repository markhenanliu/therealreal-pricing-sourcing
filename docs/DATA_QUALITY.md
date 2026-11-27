# Data quality (Track C, step 2)

How the raw crawl table becomes `data/interim/sales_clean.parquet`, what was found along the way, and what it means for the other tracks. Every number below comes from a full run of [`notebooks/02_data_quality.ipynb`](../notebooks/02_data_quality.ipynb). The step-by-step summary is also saved as [`reports/02_data_quality_summary.csv`](../reports/02_data_quality_summary.csv), because notebook outputs are stripped on commit.

## tl;dr

- **3,235,839 raw rows → 3,200,268 clean rows (98.90%).** First 513 rows with a missing or zero price are dropped; all 105 missing titles are among the rows with a missing price. Then 35,058 duplicate crawls of already-sold listings are dropped.
- **Broken window: 18 Feb – 3 Apr 2026** (45 days). It has 15 missing days, 6 short days and 3 catch-up spikes. Its 169,294 rows are flagged: exclude them from volume and days-on-market metrics, keep them for pricing.
- **`date` is the crawl date, not the sale date.** A further 34 abnormal days outside the window (145,418 rows) are crawl-timing artefacts:
  - 5 of the 10 spikes are offset by low days next to them;
  - 2 spikes are backfills of older sales (36–37% old listing IDs vs about 10% normally);
  - 3 spikes are unexplained.
- **Daily counts are unreliable on those days, but aggregates are usable.**
  - Single abnormal days are off by a median of 82%.
  - 14 of the 24 affected weeks are within 10% of expected.
  - Monthly totals are off by a median of 1.6%.
- **About half of the Monday effect is crawl artefacts.** Monday is 23% above an average day on all observed days, and 13% once abnormal days are removed.

## Cleaning logic

Steps run in this order inside [`clean_sales`](../src/trr/cleaning.py#L246).

| # | Step | What it does | Why | Rows |
|---|---|---|---|---|
| 1 | Drop invalid rows | Drops missing or zero `price_usd` and missing `title` | No usable price or item description. Done before dedupe so a listing whose first record has no price keeps its later valid record (same order as Track B) | 513 dropped (105 missing price, 408 zero price; the 105 missing titles overlap the missing prices) |
| 2 | Dedupe on `listing_id` | Keeps the first (earliest-dated) occurrence of each listing | A listing sells once. 34,956 IDs appear more than once in the raw data, 28,798 of them on both 2 and 6 Mar 2026: re-crawls, not resales. 2,171 of these IDs (6.2%) have different prices across their records; we keep the earliest record's price. Same rule as Track B | 35,058 dropped |
| 3 | Detect broken window | Applies the rule below to deduplicated daily counts | Crawl outages and catch-up spikes put rows on the wrong dates | 45 days in the window; 34 isolated days |
| 4 | `brand_clean` | `brand_slug` stripped and lowercased; `GENERIC_BRAND_SLUGS` (ring, earrings, necklace, …) → `unbranded`; missing → `unknown`. `brand_slug` itself is unchanged | Generic jewelry words are not brands. Same rule as Track B, so both tracks group brands identically | 209,857 `unknown`, 41,857 `unbranded` |
| 5 | Flag columns | `in_broken_window`: date inside the window. `is_isolated_abnormal_day`: date is an abnormal day outside it | Lets each downstream use decide what to exclude | 169,294 and 145,418 flagged |

**Broken-window rule** (PROPOSAL §2):
- **Abnormal day:** a day is abnormal if it has no rows, or if its deduplicated row count is below 50% or above 200% of the median of the 28 surrounding days. That median uses 14 days before and 14 after, and leaves out the day itself and any missing days.
- **The window:** within Feb–Apr 2026, it runs from the first to the last abnormal day, merging abnormal days fewer than 7 days apart. A cluster that crosses the edge of Feb–Apr is kept whole.
- **Isolated days:** abnormal days outside the window.

The parameters are constants at the top of [`cleaning.py`](../src/trr/cleaning.py#L46-L53).

**Outputs**

| File | Contents |
|---|---|
| `data/interim/sales_clean.parquet` | 3,200,268 rows × 14 columns: the 11 raw columns with original names and dtypes, plus `brand_clean`, `in_broken_window`, `is_isolated_abnormal_day` |
| `data/interim/broken_window.json` | Window start and end, the 34 isolated days, the rule parameters. Read it with [`load_broken_window()`](../src/trr/cleaning.py#L226). If the file is missing, that function falls back to `BROKEN_WINDOW` in `config.py`, which holds the same dates |
| `reports/02_data_quality_summary.csv` | The summary table below |

`data/` is not in git, so run notebook 02 once to create the two `data/interim` files.

**How downstream uses should treat the flags**

| Use | `in_broken_window` | `is_isolated_abnormal_day` | Why |
|---|---|---|---|
| Pricing (Track B) | Keep | Keep | The price is right even when the date is off by a few days or weeks |
| Weekly / monthly volume, YoY growth | Exclude the window's weeks | Keep, but aggregate weekly or monthly | Rows shifted between neighbouring days mostly cancel within a week and almost fully within a month |
| Days on market (Track A) | Exclude | Keep, with an option to exclude | Window sales are dated up to weeks late. Isolated days shift dates by a few days, except the two backfill days, which can make old items look slower |

## Code

| What | Where |
|---|---|
| Dedupe | [`dedupe_listings`](../src/trr/cleaning.py#L61) |
| Invalid rows | [`invalid_row_reasons`](../src/trr/cleaning.py#L74), [`drop_invalid_rows`](../src/trr/cleaning.py#L86) |
| Brand | [`clean_brand`](../src/trr/cleaning.py#L92), [`add_brand_clean`](../src/trr/cleaning.py#L99) |
| Daily counts and abnormal days | [`daily_counts`](../src/trr/cleaning.py#L107), [`surrounding_median`](../src/trr/cleaning.py#L114), [`flag_abnormal_days`](../src/trr/cleaning.py#L133) |
| Broken window | [`window_span`](../src/trr/cleaning.py#L148), [`BrokenWindow`](../src/trr/cleaning.py#L171), [`detect_broken_window`](../src/trr/cleaning.py#L183) |
| Flags | [`add_window_flags`](../src/trr/cleaning.py#L195) |
| Window JSON | [`save_broken_window`](../src/trr/cleaning.py#L207), [`load_broken_window`](../src/trr/cleaning.py#L226) |
| Full pipeline | [`clean_sales`](../src/trr/cleaning.py#L246) |
| Tests (synthetic data, plus one end-to-end test that runs only when `data/raw/` is present) | [`tests/test_cleaning.py`](../tests/test_cleaning.py) |
| Analysis and outputs | [`notebooks/02_data_quality.ipynb`](../notebooks/02_data_quality.ipynb) |

**How to reproduce**

```bash
# 1. Put the three raw files in data/raw/: part-00.parquet, part-01.parquet, part-02.parquet
pip install -e ".[dev]"
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_quality.ipynb
pytest
```

You can also open the notebook and choose Restart & Run All. It writes `data/interim/sales_clean.parquet`, `data/interim/broken_window.json`, `reports/02_data_quality_summary.csv` and the two figures below.

## Results

**Rows dropped or flagged at each step**

| Step | Action | Rows | Share of raw |
|---|---|---:|---:|
| Raw rows | | 3,235,839 | 100.00% |
| Price missing | dropped | 105 | 0.00% |
| Price = 0 | dropped | 408 | 0.01% |
| Title missing | dropped | 105 | 0.00% |
| Any invalid price or title (union) | dropped | 513 | 0.02% |
| Duplicate `listing_id` (later occurrences) | dropped | 35,058 | 1.08% |
| **Clean rows** | | **3,200,268** | **98.90%** |
| `brand_clean = 'unknown'` | flagged | 209,857 | 6.49% |
| `brand_clean = 'unbranded'` | flagged | 41,857 | 1.29% |
| `in_broken_window` | flagged | 169,294 | 5.23% |
| `is_isolated_abnormal_day` | flagged | 145,418 | 4.49% |

**Broken window, 18 Feb – 3 Apr 2026**

| Day type | Days | Clean rows |
|---|---:|---:|
| Missing (no rows) | 15 | 0 |
| Short (below 50% of median) | 6 | 6,044 |
| Spike (above 200% of median) | 3 | 71,808 |
| Normal | 21 | 91,442 |
| **Total** | **45** | **169,294** |

The missing days are 21–23 and 25–26 Feb, 18–24 and 26–27 Mar, and 3 Apr.

| Spike day | Rows (deduplicated) | × surrounding median | Excess / shortfall on the days before |
|---|---:|---:|---:|
| 2 Mar 2026 | 33,429 | 9.53 | 0.81 |
| 6 Mar 2026 | 7,343 | 2.01 | 0.74 |
| 25 Mar 2026 | 31,036 | 7.40 | 0.80 |

The last column compares each spike's rows above its surrounding median with the shortfall on the days back to the previous spike. 0.74–0.81 means each spike makes up most of the rows missing just before it: a catch-up crawl. Most of 6 Mar's raw rows were second crawls: 28,798 listings appear on both 2 and 6 Mar, and dedupe keeps only the 2 Mar row.

## Findings and issues

### `date` is the crawl date

Outside the broken window the rule flags 34 isolated abnormal days (21 low, 10 high, 3 missing), not just the 3 missing days the proposal expected. For each high day the notebook checks two things:
- **Offset ratio:** the shortfall on isolated low/missing days within 7 days before or after, divided by the spike's excess.
- **Old-ID share:** the share of the day's listing IDs below the 10th-percentile ID of nearby normal days. It is about 10% by construction on a normal day. IDs are assigned in time order, so a high share means older sales.

| Group | High days | Offset ratio | Old-ID share | Reading |
|---|---|---|---|---|
| Shifted dates (5) | 24 Mar, 2 Apr, 4 Aug, 5 Aug, 17 Aug 2025 | 2.00, 0.66, 2.25, 2.02, 1.50 | 3–10% | Recent sales dated a few days off; the low days usually come first (21–23 Mar → 24 Mar), but after the spike for 4–5 Aug |
| Backfill of older sales (2) | 16 Jun, 26 Jul 2025 | 0.43, 0.00 | 37%, 36% | Sales missed weeks earlier, dated on the crawl day |
| Unexplained (3) | 9 Jun, 10 Jun, 16 Nov 2025 | 0.46, 0.30, 0.00 | 9%, 7%, 10% | No matching gap and a normal ID mix; possibly real busy days |

Only 9 of the 24 isolated low/missing days are within a week of a high day. The rows missing on the other 15 were either picked up by a later backfill or never crawled. Together with the broken window, this answers the open question in PROPOSAL §7. `date` is the day the crawler recorded the item as sold. On normal days that is close to the sale date; on abnormal days it can be off by days (shifts) or weeks (backfills).

### Weekly vs monthly aggregation

Each period's actual total is compared with an *expected* total in which every isolated abnormal day is replaced by its surrounding median.

| Level | Result |
|---|---|
| Single abnormal days | Off by a median of 82% |
| Weeks (80 complete weeks outside the window; 24 contain isolated days) | 14 of 24 affected weeks within 10% of expected; median gap 9%, the same as the typical week-to-week change in unaffected weeks |
| Months | Median gap 1.6%; worst 9.3% (Jun 2025) |

The weekly exceptions:
- **Pairs that straddle a week boundary:** the 21–23 Mar 2025 weekend lows (−33.1%) and the Monday 24 Mar spike (+16.7%).
- **Backfill and unexplained spikes:** +34.6% in the week to 15 Jun 2025, +16.4% to 22 Jun, +20.4% to 27 Jul.
- **Low days whose rows never came back:** −11.3% to −12.9%.

### Monday effect

Mean rows per weekday, with an average day = 100:

| Days included | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---:|---:|---:|---:|---:|---:|---:|
| All observed days | 123 | 98 | 95 | 92 | 90 | 102 | 99 |
| Excluding broken window | 118 | 101 | 92 | 93 | 91 | 104 | 102 |
| Excluding all abnormal days | 113 | 100 | 93 | 93 | 94 | 106 | 101 |

6 of the 10 isolated spikes fall on a Monday or Tuesday. Removing artefacts cuts Monday's excess from 23% to 13%, and what remains may be a real weekly rhythm. Over 77 complete weeks outside the window (weeks with a missing day left out), weekly totals vary 13% (coefficient of variation) against 27% for normal single days.

### Open issues

| Issue | Detail | Owner |
|---|---|---|
| Missing brands | 28.5% of jewelry rows (155,150) have `brand_clean = 'unknown'`, against 2.1% for women's handbags and shoes. Brands could be recovered from titles or `listing_slug` | Track A (notebook 03) |
| "Complete weeks only from July 2025" (course brief) | Outside the window only 3 days are missing (23 Apr 2025, 6 Aug 2025, 7 Jul 2026), and only one of them is before July 2025. Missing days don't explain the cut-off, though the isolated abnormal days cluster in Feb–Aug 2025 (27 of 34) | Settled by a robustness check (PROPOSAL §7, 24 Nov): results hold without Feb–Jun 2025 except the overall price trend |
| DOM and crawl dates | Days on market = `date − est_list_date`, so a sale date that is really a crawl date biases DOM: by up to weeks inside the window, by a few days on shifted days, and upward on the two backfill days | Track A (notebook 06) |

### What this means for each track

| Track | Implication |
|---|---|
| A: features and sell metrics | Compute DOM only on sales outside the broken window, and test the sensitivity of the medians to dropping `is_isolated_abnormal_day`. Recover jewelry brands from titles. Use `brand_clean` from the clean table so brands match Track B |
| B: pricing | `load_pricing_sample()` reads the clean table unchanged; dedupe and price filters are already applied. Keep broken-window rows for pricing. Month fixed effects for Feb–Apr 2026 rest on crawl dates, so read those index months with care |
| C: exploration and scorecard | Use weekly or monthly volumes, never daily. Compare multi-week windows for YoY supply growth, and exclude the broken window from volume |

## Plots

![Daily volume with the broken window shaded](../reports/figures/02_daily_volume_broken_window.png)

*Look at the shaded Feb–Apr 2026 block: runs of zero days followed by two spikes of about 31–33k rows, against about 4k on a normal day. The orange dots outside it are the 34 isolated abnormal days.*

![Weekly totals with and without isolated abnormal days](../reports/figures/02_weekly_isolated_abnormal_days.png)

*Compare the blue actual line with the grey expected line. Hollow markers are affected weeks within 10% of expected. Filled markers are more than 10% off, mostly in Mar–Jul 2025; the labelled ones are the largest gaps.*
