# Notebooks

Numbered so they run in order. Each notebook reads from `data/` and writes its outputs back to `data/interim/` or `data/processed/`, never to `data/raw/`.

| # | Notebook | Step | Track | Reads | Writes |
|---|---|---|---|---|---|
| 01 | `01_exploration.ipynb` | 1. Exploration | All | raw | figures |
| 02 | `02_data_quality.ipynb` | 2. Data quality | All | raw | `interim/sales_clean.parquet` |
| 03 | `03_title_features.ipynb` | 3–4 | A | interim | `processed/title_features.parquet` |
| 04 | `04_hedonic_model.ipynb` | 3–4a, prediction fit | B | interim, 03 | `processed/hedonic_predictions.parquet`, metrics |
| 05 | `05_price_indices.ipynb` | 3–4a, index fit | B | interim, 03 | `processed/brand_price_index.parquet` |
| 06 | `06_markdowns.ipynb` | 1 / 5 | A | interim | `processed/markdowns.parquet` |
| 07 | `07_sell_speed.ipynb` | 3–4c, DOM + classifier | C | interim, 03, 04 | `processed/sell_speed.parquet`, metrics |
| 08 | `08_forecast.ipynb` | 3–4b | C | interim | `processed/forecast.parquet`, metrics |
| 09 | `09_sourcing_scorecard.ipynb` | 3–4d, 5 | A leads, all | processed | `processed/scorecard.parquet`, figures |

## Conventions

- Put reusable code in `src/trr/` and import it (`from trr.io import load_raw`). Notebooks tell the story; functions do the work.
- Keep notebooks runnable top-to-bottom (Kernel → Restart & Run All) before opening a pull request.
- Outputs are stripped automatically on commit (`nbstripout`). Save charts you need for the deck to `reports/figures/` with `trr.plotting.save_fig`.
- Exploratory scratch work goes in `notebooks/scratch/<your-name>/` (not reviewed, but do not commit data).
