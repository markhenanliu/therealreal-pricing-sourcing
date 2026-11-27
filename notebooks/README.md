# Notebooks

Numbered so they run in order. Each notebook reads from `data/` and writes its outputs back to `data/interim/` or `data/processed/`, never to `data/raw/`.

| # | Notebook | Step | Track | Reads | Writes |
|---|---|---|---|---|---|
| 01 | `01_exploration.ipynb` | 1. Exploration | C | raw | figures |
| 02 | `02_data_quality.ipynb` | 2. Data quality | C | raw | `interim/sales_clean.parquet` |
| 03 | `03_title_features.ipynb` | 3–4a, title features | A | interim | `processed/title_features.parquet` |
| 04 | `04_hedonic_model.ipynb` | 3–4b, prediction fit | B | interim, 03 | `processed/hedonic_predictions.parquet`, metrics |
| 05 | `05_price_indices.ipynb` | 3–4b, index fit | B | interim, 03; optional join check against 06 | `processed/brand_price_index.parquet`, `processed/price_momentum_segment.parquet` |
| 06 | `06_sell_metrics.ipynb` | 1 / 3–4c, DOM + markdowns | A | interim, 03 | `processed/sell_metrics_listing.parquet`, `processed/sell_metrics_segment.parquet` |
| 07 | `07_sourcing_scorecard.ipynb` | 3–4c, 5 | C | 05, 06 | `processed/scorecard.parquet`, figures |

Track and step numbers follow [`docs/PROPOSAL.md`](../docs/PROPOSAL.md) §3 and §6.

## Conventions

- Put reusable code in `src/trr/` and import it (`from trr.io import load_raw`). Notebooks tell the story; functions do the work.
- Keep notebooks runnable top-to-bottom (Kernel → Restart & Run All) before opening a pull request.
- Outputs are stripped automatically on commit (`nbstripout`). Save charts you need for the deck to `reports/figures/` with `trr.plotting.save_fig`.
- Exploratory scratch work goes in `notebooks/scratch/<your-name>/` (not reviewed, but do not commit data).
