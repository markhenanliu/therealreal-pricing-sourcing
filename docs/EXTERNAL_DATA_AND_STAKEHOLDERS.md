# Steps 7 and 8: external data and stakeholders (draft for Track C)

**Status:** first draft by Mark (Track A), 24 Nov 2026, for Cynthia to build the deck sections from. Not slides: this is the content and the evidence. Edit freely. Updated by Cynthia (Track C), 27 Nov 2026: the placeholders waiting on notebook 05 are filled from notebook 05 (price indices) and notebook 07 (sourcing scorecard).
**Assignment wording.** Step 7: "Give an outline what additional external data sources the company should acquire to enhance the model." Step 8: "Give an assessment which stakeholders are most affected by the model and results."

Numbers come from notebooks 01–07, `reports/` and the checks recorded in `docs/PROPOSAL.md`. Price momentum is from Sara's notebook 05 (`data/processed/price_momentum_segment.parquet`, `data/processed/brand_price_index.parquet`); quadrants and GMV (gross merchandise value) shares are from notebook 07 (`reports/07_sourcing_scorecard.csv`). Momentum compares Apr–Sep 2026 with Oct 2025–Mar 2026, holding title attributes constant, and is read **against the segment's category** (`momentum_vs_category`).

---

## Step 7: Data The RealReal should acquire

### How the course frames it

- **Five data families** (S1 p53–68): sales/POS (point of sale), basket/panel, web analytics, interest data (search, social, AI assistants), external data (weather, footfall, macro). Our dataset is only the first: a crawl of sold listings.
- **Is it known at decision time?** (S3 p31). Data only helps if it exists when the decision is made: when TRR prices an item at intake, or when the sales team decides where to source.
- **Search as an early signal** (S3 p37, p65): interest data leads sales.
- **Sales data hides unmet demand** (S3 p66; S4 p66): you never see the items that didn't sell or weren't stocked.
- **Crawled prices miss checkout codes** (S4 p73): a crawled price is not always the price paid.

### Recommended sources, by priority

We are TRR's data scientists, so some of the most valuable data is **internal to TRR but missing from the crawl**. The assignment says "external"; listing internal sources first and labelling them as such is the honest answer, since they fix the biggest gaps.

| # | Gap in our model (evidence) | Data to acquire | Internal / external | What it improves | Known at decision time? |
|---|---|---|---|---|---|
| 1 | **Condition is missing.** Titles carry no condition grade. The pricing model misses most on expensive items: before title features, notebook 04 underpriced items above $2,500 by roughly 40–66% at the median, and the largest errors are crocodile Birkins and large diamonds. Title features help, but condition stays unseen | TRR's condition grade (e.g. pristine / excellent / very good / good / fair), authentication notes and product photos | Internal | Pricing accuracy, especially the luxury tail; photos would also allow image features (S3 p109–114; the project data has no images, S3 p110) | Yes: graded at intake |
| 2 | **Markdowns are only partly visible.** We flag a markdown when the price ends in .25/.50/.75, a lower bound. Markdown share jumps from 13–21% of sales in weeks 0–4 on market to 29–46% in weeks 6–8 | List price at intake, every price change with its date, promo codes applied at checkout | Internal | Exact discount depth and timing; lets TRR test whether the six-week markdown step pays | Yes |
| 3 | **Only sold items are observed.** Days on market are measured on items that sold, so slow sellers that never sold are missing | Unsold and withdrawn listings, returns, items sent back to consignors | Internal | True sell-through rate by segment; removes the selection in our sell-speed numbers | Yes |
| 4 | **No anchor to the primary market.** We can't say whether resale prices move because retail prices moved | Brand boutique list prices and price-increase dates (Chanel, Hermès, Louis Vuitton…), from brand sites or a price tracker | External | Resale value as a share of retail ("value retention"), a cleaner brand-strength measure for the scorecard | Yes, published |
| 5 | **No view of competitors.** TRR's prices could be high or low against the market | Resale prices and sell-through on Fashionphile, Rebag, Vestiaire Collective, eBay (crawled, like our data) | External | Price positioning by brand and model; where TRR wins or loses consignors | Yes, with a crawl lag |
| 6 | **No leading signal of demand.** Our supply-growth numbers look backwards (YoY, year-over-year, 1 Aug – 17 Oct) | Google Trends and social mentions by brand and model; AI-assistant referral traffic (S4 p19–28) | External | Which brands and models to source before demand peaks | Partly: search is near real-time |
| 7 | **Macro and policy context.** Luxury demand moves with wealth and trade costs | Equity market index, consumer confidence, USD exchange rates, tariff changes (the de minimis research talk, S1 p104–140) | External | Explaining shifts in demand and cross-border buying | With a reporting lag; forecast it first (S3 p31) |

**Suggested top three for the slide:** condition grades and photos (1), list-price and markdown history (2), and unsold listings (3). They fix the three biggest weaknesses of the current model, and TRR already owns them. Competitor prices (5) are the best external buy.

**What we would not buy.** Weather or footfall data (S1, S3 p32–35): they matter for physical stores and daily demand, but TRR is online-first and our decisions are at intake and sourcing, not daily stocking.

---

## Step 8: Who is most affected

### How the course frames it

- **Six stakeholder groups** (S1 p14–29): brands/manufacturers, retailers, marketplaces, advertisers/retail media, supply chain, market research/data providers. TRR is a marketplace; consignors are its suppliers.
- **Who gains, who loses, what do you recommend** (S4 p57), written as a **Stakeholder | Implication** table (S4 p66, p70, p74; the Signet diamonds case on p70 is the closest example).
- **Ethics checklist** (S4 p48–53): is it morally wrong, would it alienate customers, is it illegal; and "could the difference follow race, gender or age?"

### What our results say

- **Pricing model** (notebooks 03–04): with title features it explains log price on unseen months far better than a price list (log R² 0.746 vs 0.676 for the brand × subcategory median). Estimated price ratios: Birkin bags 9.6× and Kelly bags 7.9× relative to Hermès bags in the same subcategory with no named model. For jewelry, 18K gold is 4.1× and platinum 3.8× relative to jewelry with no metal named. The estimated ratios for items with tags and items marked vintage are 1.8× and 0.8×, respectively. Weak spots: expensive and rare items.
- **Sell speed and markdowns** (notebook 06): median 50 days on market (handbags 41, shoes 53, jewelry 57). Markdowns step up after about six weeks. Over the last 6 months, the markdown share of handbags rose sharply for the biggest brands: Gucci 33% → 47%, Prada 33% → 47%, Louis Vuitton 27% → 40%.
- **Segments** (notebooks 05–07, brand family × category):

  | Segment | Median days on market | Sold within 30 days | Markdown share (all / last 6 months) | YoY supply growth | Price vs category (05) | Scorecard quadrant (07) |
  |---|---|---|---|---|---|---|
  | Hermès handbags | 61 | 20% | 11% / 17% | +17% | +7.4% | Source selectively |
  | Chanel handbags | 53 | 27% | 18% / 27% | 0% | +9.1% | Source selectively |
  | Louis Vuitton handbags | 46 | 35% | 27% / 40% | −5% | +2.9% | Source selectively |
  | Fendi handbags | 36 | 42% | 28% / 36% | −19% | +4.3% | Source selectively (slow on the 30-day tie-break) |
  | Coach handbags | 36 | 44% | 31% / 36% | +66% | −16.6% | Volume play (borderline tie-break) |
  | Clare V handbags | 29 | 53% | 33% / 38% | −16% | +2.2%, band includes 0 | No clear price signal |
  | Unbranded fine jewelry: rings | 78 | 15% | 21% / 25% | +9% | −1.8% | Deprioritize |

- **Price trends by brand** (notebook 05, quality-adjusted): whole categories fell between the two windows (handbags −6.1%, shoes −8.4%; rings +2.2%), partly seasonally, so segments are read against their category. Of 496 segments, 113 outpace their category, 161 lag, 217 are in line and 5 can't be estimated. **Gaining:** Christian Louboutin shoes +9.8%, Chanel handbags +9.1%, Manolo Blahnik shoes +8.7%, Hermès handbags +7.4%, Jimmy Choo shoes +7.3%, Prada shoes +6.8%, Louis Vuitton handbags +2.9%. **Losing:** Coach handbags −16.6%, Kate Spade handbags −10.8%, Stuart Weitzman shoes −10.5%. Chanel handbags' index is 108.1 in Sep 2026 (March 2025 = 100; 95% band 105.0–111.0); the March 2026 peak of 114.8 falls in the broken crawl window and is not treated as confirmed. Don't use supply growth as a stand-in: Fendi's −19% is fewer items sold, not lower prices (Fendi handbags are +4.3% against handbags).
- **Scorecard** (notebook 07): 274 of the 496 segments have a clear price signal and get a quadrant: Source aggressively 69 (42 of them shoes), Source selectively 44, Volume play 63, Deprioritize 98. Source selectively holds 22% of the scorecard's sales but 46% of its GMV. All 274 keep their quadrant after refitting the segments and their category baselines without the broken-window sales.

### Stakeholder table (draft)

Ordered from most to least affected.

| Stakeholder | Implication | Gains or loses | Recommendation |
|---|---|---|---|
| **Consignors** (TRR's suppliers) | Their payout is a share of the sale price. A better intake price means fewer items sitting past six weeks and fewer markdowns, which cut their payout. But the model underprices rare luxury items | Gain on mainstream items; **risk of loss on rare, expensive items** | Use the model as a guide, not an automatic price, above ~$2,500; show consignors the comparable sales behind a price |
| **TRR pricing team** | Gets a price suggestion at intake with readable reasons (model, metal, carat, tags). The first six weeks are the window to sell at full price | Gain | Price right at intake rather than relying on the markdown schedule; review the six-week markdown step with list-price data (Step 7, item 2) |
| **TRR sourcing / sales reps** | Fast-selling contemporary handbag brands (Clare V, Tumi, Fendi, vintage YSL: 29–36 days, 42–53% sold within 30 days) are shrinking in supply (−5% to −19% YoY). Hermès and Chanel sell slowly but hold price | Gain: clear targets | Chase supply in fast-selling, shrinking segments; for Hermès and Chanel, accept slower sales because markdowns are low. The 2×2 (notebook 07) sharpens this: **Source aggressively** is led by Gucci, Christian Louboutin, Prada, Jimmy Choo and Manolo Blahnik shoes (price outpacing shoes, 3–13 days faster than the shoes median) and includes vintage YSL handbags (+6.5% vs handbags). Hermès, Chanel and Louis Vuitton handbags are **Source selectively**. Among the fast handbag brands, Tumi is a **Volume play** (price −11.5% vs handbags) and Clare V has no clear price signal, so speed alone isn't a reason to chase them |
| **TRR merchandising and finance** | Markdowns are rising across the biggest handbag brands, which lowers revenue per item and TRR's commission | Lose if the trend continues | Track markdown share as a KPI (key performance indicator) next to volume; find out whether the rise is demand, supply or policy (needs Step 7 data). Notebook 07: the median markdown share is 28–31% in every quadrant and rose about 5–7 points in the last six months in all of them, so it's broad, not confined to weak segments |
| **Buyers** | More of what sells, priced more consistently; fewer deep discounts if intake prices improve | Mixed: fewer bargains, better availability | Keep a clearly labelled markdown channel for bargain hunters |
| **Luxury brands** | Resale value signals brand strength; Hermès holds price with few markdowns | Hermès-like brands gain; brands with fast discounting lose image | Gaining resale value against their category (notebook 05): Christian Louboutin shoes +9.8%, Chanel handbags +9.1%, Manolo Blahnik shoes +8.7%, Hermès handbags +7.4%. Losing: Coach handbags −16.6%, Kate Spade handbags −10.8%, Stuart Weitzman shoes −10.5% |
| **Investors** | Markdown share and sell speed drive revenue per item; the forward-looking story is margin, not volume | Depends on the markdown trend | Report markdown share and days on market alongside GMV (gross merchandise value). The slow-selling, price-outpacing **Source selectively** segments are 22% of the scorecard's sales but 46% of its GMV (notebook 07), so GMV depends on a few luxury handbag segments |
| **Analysts (us)** | Dates are crawl dates; markdowns are a lower bound; only sold items are seen; the overall price trend depends on the start date (+3.9% a year with Feb–Jun 2025, −1.1% without) | — | State these limits on the data slide; make no overall price-trend claim |

### Ethics check (S4 p48–53)

- **Morally wrong?** The model prices items from brand, category and title only. It uses no consignor or buyer attributes, so price differences can't follow race, gender or age.
- **Alienating?** Systematically underpricing rare items would hurt TRR's most valuable consignors. Hence the recommendation to keep a human review above ~$2,500 and show comparables.
- **Illegal?** No personal data is used; no individual pricing of buyers.

---

## For the deck (suggestion)

- **Step 7:** one slide with the gap → data → what it improves table, cut to the top four rows (items 1, 2, 3 and 5).
- **Step 8:** one slide with the stakeholder table, cut to the top five rows, plus one line on the ethics check.
- Both fit the 90–120 seconds per slide in PROPOSAL §5 (slide 11).
