# therealreal-pricing-sourcing

Pricing and sourcing analytics for **The RealReal**, a luxury consignment marketplace. Group final project for Retail Analytics (UCLA Anderson, Fall 2026).

Using 3.2 million sold listings (women's handbags, shoes and jewelry, Feb 2025 – Oct 2026), we build:

1. **Hedonic price model**: predicts an item's sold price from its brand, category and title, and shows which title attributes move price.
2. **Brand price indices**: quality-adjusted price trends per brand over time (the Chanel handbag case at scale).
3. **Sourcing scorecard**: a 2×2 of brand × subcategory segments by price momentum and sell speed (days on market), with markdown share and supply growth, to guide where TRR's sales team sources inventory.

The full plan, data findings and timeline are in **[docs/PROPOSAL.md](docs/PROPOSAL.md)**.

---

## Key findings

- **The crawl date isn't always the sale date.** Of 3,235,839 raw rows, 3,200,268 are clean after dropping missing prices and repeat crawls. The crawl broke from 18 Feb to 3 Apr 2026, so the 169,294 sales in that window are flagged: excluded from volume and days on market, kept for pricing. ([02](notebooks/02_data_quality.ipynb))
- **Titles carry a lot of price.** Brands were recovered for 60,555 rows, and 133 title attributes were extracted. With them, an interpretable OLS model predicts unseen months (Jul–Oct 2026) at log R² **0.746** and MAE **$269**, against **0.676** and **$321** for a brand × subcategory median. A Birkin sells for 5.5× other Hermès bags in the same subcategory, and 18K gold jewelry for 4.0× jewelry with no metal named. ([03](notebooks/03_title_features.ipynb), [04](notebooks/04_hedonic_model.ipynb))
- **Price momentum is relative to the category.** Holding title attributes fixed, handbags as a whole fell 6.1% from Oct 2025–Mar 2026 to Apr–Sep 2026, but **Chanel handbags outpaced handbags by 9.1%**. Their index is 108.1 in Sep 2026 (March 2025 = 100; 95% band 105.0–111.0). The March 2026 peak of 114.8 falls in the broken crawl window and is not treated as confirmed. Coach handbags lag by 16.6%. ([05](notebooks/05_price_indices.ipynb))
- **The first six weeks are the full-price window.** The median item sells in 50 days. Items sold in their first 5 weeks carry a markdown 13–21% of the time, against 29–46% in weeks 6–8, peaking near 52% for handbags and shoes in week 8. ([06](notebooks/06_sell_metrics.ipynb))
- **The scorecard puts the money in "Source selectively".** 276 of 496 segments have a clear price signal: Source aggressively 69 (42 of them shoes), Source selectively 45, Volume play 63, Deprioritize 99. Source selectively (Louis Vuitton, Gucci, Chanel and Hermès handbags, Chanel shoes) is 22% of the scorecard's sales but **47% of its GMV**. ([07](notebooks/07_sourcing_scorecard.ipynb))
- **Markdowns are rising.** Over the last 6 months, the markdown share of handbags rose from 33% to 47% for Gucci and Prada and from 27% to 40% for Louis Vuitton. Across all four quadrants the median rose about 5–7 points. ([06](notebooks/06_sell_metrics.ipynb), [07](notebooks/07_sourcing_scorecard.ipynb))

All numbers are Grips Intelligence estimates of sold listings. Markdown shares are a lower bound: they count only prices ending in .25/.50/.75.

## Results at a glance

**Sourcing scorecard:** brand × category segments by price momentum against their category (x) and sell speed against their category (y); bubble size is sales.

![Sourcing scorecard bubble chart](reports/figures/07_scorecard_bubble.png)

**Brand price indices, handbags:** quality-adjusted, March 2025 = 100, with 95% bootstrap bands.

![Handbag brand price indices](reports/figures/05_brand_indices_handbags.png)

**Markdown share by weeks on market:** the step up after about six weeks.

![Markdown share by weeks on market](reports/figures/06_markdown_share_by_weeks_on_market.png)

**Broken crawl window, 18 Feb – 3 Apr 2026:** missing days and catch-up spikes in daily volume.

![Daily volume around the broken window](reports/figures/02_daily_volume_broken_window.png)

## Quick start

```bash
git clone git@github.com:markhenanliu/therealreal-pricing-sourcing.git
cd therealreal-pricing-sourcing

# Option A: conda
conda env create -f environment.yml
conda activate trr

# Option B: plain venv
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Git hooks: lint code and strip notebook outputs on commit
pre-commit install
```

Then put the three raw parquet files in `data/raw/` (see [data/README.md](data/README.md)) and check:

```bash
python -c "from trr.io import load_raw; print(load_raw().shape)"   # (3235839, 11)
pytest
```

## Reproduce

1. Put the three raw files in `data/raw/` (`part-00.parquet`, `part-01.parquet`, `part-02.parquet`; see [data/README.md](data/README.md)).
2. Install the package and its dev tools:

   ```bash
   pip install -e ".[dev]"
   ```

3. Run everything with one command, about 11 minutes on a laptop:

   ```bash
   bash scripts/run_all.sh
   ```

   It runs the notebooks in dependency order (02 → 03 → 06 → 04 → 05 → 07 → 01) and then the tests, and stops at the first failure.
   - **Outputs:** tables go to `data/interim/` and `data/processed/`, summary tables and figures to `reports/`. Executed copies of the notebooks, with their outputs, go to `build/notebooks/` (not in git); the notebooks in `notebooks/` stay unchanged.
   - **Slow steps:** 04 fits OLS, a TF-IDF Ridge model and boosted trees on 2.6M training sales (about 5 minutes). 05 refits each of 496 segments 200 times for its bootstrap bands (about 2.5 minutes; `N_BOOT` in `src/trr/indices.py`).
   - **Figures:** rerunning rewrites the PNGs in `reports/figures/`. Git shows them as changed even when the numbers are identical.
   - **One notebook at a time:** `jupyter nbconvert --to notebook --execute --output-dir build/notebooks notebooks/<name>.ipynb`, in the order above (each reads earlier notebooks' outputs; see [notebooks/README.md](notebooks/README.md)).

## Documentation

- [docs/PROPOSAL.md](docs/PROPOSAL.md): plan, methods, work split and decision log
- [docs/DATA_QUALITY.md](docs/DATA_QUALITY.md): crawl problems, the broken window and how each metric handles them
- [docs/EXTERNAL_DATA_AND_STAKEHOLDERS.md](docs/EXTERNAL_DATA_AND_STAKEHOLDERS.md): steps 7 and 8, data to acquire and stakeholder impact
- [docs/data_dictionary.md](docs/data_dictionary.md): columns, derived fields and known issues
- [notebooks/README.md](notebooks/README.md): what each notebook reads and writes

## Repository layout

```
├── data/                  # NOT in git: raw/ interim/ processed/ (see data/README.md)
├── docs/
│   ├── PROPOSAL.md        # plan, data findings, work split, decision log
│   └── data_dictionary.md # columns, derived fields, known issues
├── notebooks/             # numbered analysis notebooks 01–07 (see notebooks/README.md)
├── reports/               # summary tables (CSV) and figures/ exported for the deck
├── scripts/run_all.sh     # reproduce everything: notebooks 01–07, then the tests
├── src/trr/               # reusable code: loading, cleaning, features, sell metrics, pricing, indices, scorecard
├── tests/                 # pytest checks: cleaning, features, sell metrics, pricing, indices, scorecard
├── environment.yml        # conda environment
└── pyproject.toml         # package metadata, dependencies, ruff and pytest config
```

## Working together

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: branch from `main`, open a pull request, get one teammate's review, then merge. Never commit data or course PDFs.

## Data and licensing

The dataset is a Grips Intelligence model estimate built from web crawls of therealreal.com, provided for course use only. Figures are estimates, not The RealReal's reported numbers. Raw data is excluded from this repository and should not be redistributed.

## Team

| Name | GitHub | Track |
|---|---|---|
| Mark Liu | @markhenanliu | A. Features & sell metrics |
| Sara Sun | @rou-sun | B. Pricing |
| Cynthia | @cynthia250401 | C. Story & deck |
