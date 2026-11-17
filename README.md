# therealreal-pricing-sourcing

Pricing and sourcing analytics for **The RealReal**, a luxury consignment marketplace. Group final project for Retail Analytics (UCLA Anderson, Fall 2026).

Using 3.2 million sold listings (women's handbags, shoes and jewelry, Feb 2025 – Oct 2026), we build:

1. **Hedonic price model**: predicts an item's sold price from its brand, category and title, and shows which title attributes move price.
2. **Brand price indices**: quality-adjusted price trends per brand over time (the Chanel handbag case at scale).
3. **Sell-speed classifier**: predicts whether an item sells within 30 days of listing.
4. **Supply/volume forecast**: weekly items sold by category and top brand.
5. **Sourcing scorecard**: ranks brand × subcategory segments by price trend, sell speed, markdown intensity and forecast growth, to guide where TRR's sales team sources inventory.

The full plan, data findings and timeline are in **[docs/PROPOSAL.md](docs/PROPOSAL.md)**.

---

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

### Pricing and brand indices (notebooks 04–05)

These notebooks now run from the raw files when the cleaned table and title-feature
table are not available yet. They use the same deterministic one-in-eight listing
sample, keep the first positive-price observation per listing, and save model
outputs under ignored `data/processed/`. To use parquet files outside this repo,
set `TRR_RAW_DIR` to their directory before launching Jupyter. Run notebook 04
before 05 for the project narrative, though 05 can execute independently.

Notebook 04 compares a TF-IDF/title, brand, category, and time-trend Ridge model
with a brand × category median on a July–October 2026 holdout. Notebook 05 fits
separate within-brand month-effect models and indexes March 2025 to 100. Charts
are exported to `reports/figures/`. Both analyze *sold* listings only; the
index controls observed listing text and categories, not condition or selection
into sales.

## Repository layout

```
├── data/                  # NOT in git: raw/ interim/ processed/ (see data/README.md)
├── docs/
│   ├── PROPOSAL.md        # plan, data findings, work split, decision log
│   └── data_dictionary.md # columns, derived fields, known issues
├── notebooks/             # numbered analysis notebooks 01–09 (see notebooks/README.md)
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
| Mark Liu | @markhenanliu | TBD |
| Rou Sun | @rou-sun | TBD |
| Cynthia | @cynthia250401 | TBD |
