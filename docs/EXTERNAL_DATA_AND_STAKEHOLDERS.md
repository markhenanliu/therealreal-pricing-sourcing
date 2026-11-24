# Steps 7 and 8: external data and stakeholders (draft for Track C)

**Status:** first draft by Mark (Track A), 24 Nov 2026, for Cynthia to build the deck sections from. Not slides: this is the content and the evidence. Edit freely.
**Assignment wording.** Step 7: "Give an outline what additional external data sources the company should acquire to enhance the model." Step 8: "Give an assessment which stakeholders are most affected by the model and results."

Numbers come from notebooks 01–06 and the checks recorded in `docs/PROPOSAL.md`. Items marked **[from 05]** depend on Sara's brand price indices (notebook 05, not merged yet) and should be filled in once they exist.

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

- **Pricing model** (notebooks 03–04): with title features it explains log price on unseen months far better than a price list (log R² 0.746 vs 0.676 for the brand × subcategory median). Readable effects: a Birkin sells for 5.5× other Hermès bags in the same subcategory; 18K gold 4.0× and platinum 3.8× vs jewelry with no metal named; "w/ Tags" 1.8×; vintage 0.8×. Weak spots: expensive and rare items.
- **Sell speed and markdowns** (notebook 06): median 50 days on market (handbags 41, shoes 53, jewelry 57). Markdowns step up after about six weeks. Over the last 6 months, the markdown share of handbags rose sharply for the biggest brands: Gucci 33% → 47%, Prada 33% → 47%, Louis Vuitton 27% → 40%.
- **Segments** (notebook 06, brand family × category):

  | Segment | Median days on market | Sold within 30 days | Markdown share (all / last 6 months) | YoY supply growth |
  |---|---|---|---|---|
  | Hermès handbags | 61 | 20% | 11% / 17% | +17% |
  | Chanel handbags | 53 | 27% | 18% / 27% | 0% |
  | Louis Vuitton handbags | 46 | 35% | 27% / 40% | −5% |
  | Fendi handbags | 36 | 42% | 28% / 36% | −19% |
  | Coach handbags | 36 | 44% | 31% / 36% | +66% |
  | Clare V handbags | 29 | 53% | 33% / 38% | −16% |
  | Unbranded fine jewelry: rings | 78 | 15% | 21% / 25% | +9% |

- **Price trends by brand:** **[from 05]** which brands gain or lose resale value, quality-adjusted. Don't use supply growth as a stand-in: Fendi's −19% is fewer items sold, not lower prices.

### Stakeholder table (draft)

Ordered from most to least affected.

| Stakeholder | Implication | Gains or loses | Recommendation |
|---|---|---|---|
| **Consignors** (TRR's suppliers) | Their payout is a share of the sale price. A better intake price means fewer items sitting past six weeks and fewer markdowns, which cut their payout. But the model underprices rare luxury items | Gain on mainstream items; **risk of loss on rare, expensive items** | Use the model as a guide, not an automatic price, above ~$2,500; show consignors the comparable sales behind a price |
| **TRR pricing team** | Gets a price suggestion at intake with readable reasons (model, metal, carat, tags). The first six weeks are the window to sell at full price | Gain | Price right at intake rather than relying on the markdown schedule; review the six-week markdown step with list-price data (Step 7, item 2) |
| **TRR sourcing / sales reps** | Fast-selling contemporary handbag brands (Clare V, Tumi, Fendi, vintage YSL: 29–36 days, 42–53% sold within 30 days) are shrinking in supply (−5% to −19% YoY). Hermès and Chanel sell slowly but hold price | Gain: clear targets | Chase supply in fast-selling, shrinking segments; for Hermès and Chanel, accept slower sales because markdowns are low. **[from 05]** add price momentum to complete the 2×2 |
| **TRR merchandising and finance** | Markdowns are rising across the biggest handbag brands, which lowers revenue per item and TRR's commission | Lose if the trend continues | Track markdown share as a KPI (key performance indicator) next to volume; find out whether the rise is demand, supply or policy (needs Step 7 data) |
| **Buyers** | More of what sells, priced more consistently; fewer deep discounts if intake prices improve | Mixed: fewer bargains, better availability | Keep a clearly labelled markdown channel for bargain hunters |
| **Luxury brands** | Resale value signals brand strength; Hermès holds price with few markdowns | Hermès-like brands gain; brands with fast discounting lose image | **[from 05]** name brands gaining and losing resale value |
| **Investors** | Markdown share and sell speed drive revenue per item; the forward-looking story is margin, not volume | Depends on the markdown trend | Report markdown share and days on market alongside GMV (gross merchandise value) |
| **Analysts (us)** | Dates are crawl dates; markdowns are a lower bound; only sold items are seen; the overall price trend depends on the start date (+4.0% a year with Feb–Jun 2025, −1.1% without) | — | State these limits on the data slide; make no overall price-trend claim |

### Ethics check (S4 p48–53)

- **Morally wrong?** The model prices items from brand, category and title only. It uses no consignor or buyer attributes, so price differences can't follow race, gender or age.
- **Alienating?** Systematically underpricing rare items would hurt TRR's most valuable consignors. Hence the recommendation to keep a human review above ~$2,500 and show comparables.
- **Illegal?** No personal data is used; no individual pricing of buyers.

---

## For the deck (suggestion)

- **Step 7:** one slide with the gap → data → what it improves table, cut to the top four rows (items 1, 2, 3 and 5).
- **Step 8:** one slide with the stakeholder table, cut to the top five rows, plus one line on the ethics check.
- Both fit the 90–120 seconds per slide in PROPOSAL §5 (slide 11).
