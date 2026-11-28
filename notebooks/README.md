# Notebooks

Numbered by step. `bash scripts/run_all.sh` runs them all in this order: **02 → 03 → 06 → 04 → 05 → 07 → 01** (06 before 05 so that 05's join check against 06 runs; 01 needs 02's output). Each notebook reads from `data/` and writes tables to `data/interim/` or `data/processed/` (never `data/raw/`), small summary tables to `reports/`, and charts to `reports/figures/`.

| # | Notebook | Step | Track | Reads | Writes |
|---|---|---|---|---|---|
| 01 | `01_exploration.ipynb` | 1. Exploration | C | `interim/sales_clean.parquet`, `interim/broken_window.json` (02) | figures `01_*.png` |
| 02 | `02_data_quality.ipynb` | 2. Data quality | C | `raw/part-0*.parquet` | `interim/sales_clean.parquet`, `interim/broken_window.json`, `reports/02_data_quality_summary.csv`, figures `02_*.png` |
| 03 | `03_title_features.ipynb` | 3–4a, title features | A | `interim/sales_clean.parquet` (02) | `processed/title_features.parquet`, figures `03_*.png` |
| 04 | `04_hedonic_model.ipynb` | 3–4b, prediction fit | B | `interim/sales_clean.parquet` (02), `processed/title_features.parquet` (03) | `processed/hedonic_predictions.parquet`, `processed/hedonic_ols_coefficients.csv`, `reports/04_holdout_metrics.csv`, `reports/04_holdout_counts.csv`, `reports/04_title_terms_for_track_a.csv`, figures `04_*.png` |
| 05 | `05_price_indices.ipynb` | 3–4b, index fit | B | `interim/sales_clean.parquet` (02), `processed/title_features.parquet` (03); `processed/sell_metrics_segment.parquet` (06) for an optional join check, skipped if 06 hasn't run | `processed/brand_price_index.parquet`, `processed/price_momentum_segment.parquet`, figures `05_*.png` |
| 06 | `06_sell_metrics.ipynb` | 1 / 3–4c, DOM + markdowns | A | `interim/sales_clean.parquet` (02), `processed/title_features.parquet` (03) | `processed/sell_metrics_listing.parquet`, `processed/sell_metrics_segment.parquet`, figure `06_*.png` |
| 07 | `07_sourcing_scorecard.ipynb` | 3–4c, 5. Scorecard | C | `processed/price_momentum_segment.parquet` (05), `processed/sell_metrics_segment.parquet` (06), `interim/sales_clean.parquet` (02) and `processed/title_features.parquet` (03) for GMV | `processed/scorecard.parquet`, `reports/07_sourcing_scorecard.csv`, figures `07_*.png` |

Paths in the table are relative to `data/` unless they start with `reports/`. Figures go to `reports/figures/`.

Track and step numbers follow [`docs/PROPOSAL.md`](../docs/PROPOSAL.md) §3 and §6.

## Conventions

- Put reusable code in `src/trr/` and import it (`from trr.io import load_raw`). Notebooks tell the story; functions do the work.
- Keep notebooks runnable top-to-bottom (Kernel → Restart & Run All) before opening a pull request.
- Outputs are stripped automatically on commit (`nbstripout`). Save charts you need for the deck to `reports/figures/` with `trr.plotting.save_fig`.
- Exploratory scratch work goes in `notebooks/scratch/<your-name>/` (not reviewed, but do not commit data).
