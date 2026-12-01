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
- **Titles carry a lot of price.** Brands were recovered for 60,555 rows, and 134 title attributes were extracted. With them, an interpretable OLS model predicts unseen months (Jul–Oct 2026) at log R² **0.746** and MAE **$267**, against **0.676** and **$321** for a brand × subcategory median. The model estimates price ratios of 9.6× for Birkin bags and 7.9× for Kelly bags relative to Hermès bags in the same subcategory with no named model. The ratio for 18K gold jewelry is 4.1× relative to jewelry with no metal named. ([03](notebooks/03_title_features.ipynb), [04](notebooks/04_hedonic_model.ipynb))
- **Price momentum is relative to the category.** Holding title attributes fixed, handbags as a whole fell 6.1% from Oct 2025–Mar 2026 to Apr–Sep 2026, but **Chanel handbags outpaced handbags by 9.1%**. Their index is 108.1 in Sep 2026 (March 2025 = 100; 95% band 105.0–111.0). The March 2026 peak of 114.8 falls in the broken crawl window and is not treated as confirmed. Coach handbags lag by 16.6%. ([05](notebooks/05_price_indices.ipynb))
- **The first six weeks are the full-price window.** The median item sells in 50 days. Items sold in their first 5 weeks carry a markdown 13–21% of the time, against 29–46% in weeks 6–8, peaking near 52% for handbags and shoes in week 8. ([06](notebooks/06_sell_metrics.ipynb))
- **The scorecard puts the money in "Source selectively".** 274 of 496 segments have a clear price signal: Source aggressively 69 (42 of them shoes), Source selectively 44, Volume play 63, Deprioritize 98. Source selectively (Louis Vuitton, Gucci, Chanel and Hermès handbags, Chanel shoes) is 22% of the scorecard's sales but **46% of its GMV**. ([07](notebooks/07_sourcing_scorecard.ipynb))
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

3. Run the notebooks in order. Each one reads the previous ones' outputs from `data/` (see [notebooks/README.md](notebooks/README.md)):

   ```bash
   RUN="jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1"
   $RUN notebooks/02_data_quality.ipynb       # clean table + broken window
   $RUN notebooks/03_title_features.ipynb     # brands and title attributes
   $RUN notebooks/04_hedonic_model.ipynb      # slow: pricing models on 2.6M training sales
   $RUN notebooks/05_price_indices.ipynb      # slowest: 496 segment fits x 200 bootstrap refits
   $RUN notebooks/06_sell_metrics.ipynb       # days on market and markdowns
   $RUN notebooks/07_sourcing_scorecard.ipynb # scorecard, needs 05 and 06
   $RUN notebooks/01_exploration.ipynb        # optional, needs 02
   ```

   - **Slow steps:** 05 refits each segment 200 times for its bootstrap bands (`N_BOOT` in `src/trr/indices.py`). 04 fits OLS, a TF-IDF Ridge model and boosted trees on the full training set. The other notebooks are much faster.
   - On a fresh run, 05's optional join check against 06 is skipped because 06 hasn't run yet. Rerun 05 after 06 to include it.
   - `--inplace` writes outputs into the notebooks. The pre-commit hook (`nbstripout`) strips them on commit.

4. Run the tests:

   ```bash
   pytest
   ```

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
├── reports/figures/       # charts exported for the deck
├── src/trr/               # reusable code: paths, loading, cleaning, plotting
├── tests/                 # pytest checks on loading and cleaning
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
