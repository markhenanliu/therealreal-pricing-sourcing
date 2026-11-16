# Notebooks

Numbered so they run in order. Each notebook reads from `data/` and writes its outputs back to `data/interim/` or `data/processed/`, never to `data/raw/`.

| # | Notebook | Step | Reads | Writes |
|---|---|---|---|---|
| 01 | `01_exploration.ipynb` | 1. Exploration | raw | figures |
| 02 | `02_data_quality.ipynb` | 2. Data quality | raw | `interim/sales_clean.parquet` |
| 03 | `03_title_features.ipynb` | Track A | interim | `processed/title_features.parquet` |
| 04 | `04_hedonic_model.ipynb` | Track B | processed | model metrics, figures |
| 05 | `05_price_indices.ipynb` | Track B | processed | `processed/brand_price_index.parquet` |
| 06 | `06_dom_markdowns.ipynb` | Track C | interim | `processed/dom_markdowns.parquet` |
| 07 | `07_forecast.ipynb` | Track C | interim | `processed/forecast.parquet` |
| 08 | `08_sourcing_scorecard.ipynb` | Join | processed | `processed/scorecard.parquet`, figures |

## Conventions

- Put reusable code in `src/trr/` and import it (`from trr.io import load_raw`). Notebooks tell the story; functions do the work.
- Keep notebooks runnable top-to-bottom (Kernel → Restart & Run All) before opening a pull request.
- Outputs are stripped automatically on commit (`nbstripout`). Save charts you need for the deck to `reports/figures/` with `trr.plotting.save_fig`.
- Exploratory scratch work goes in `notebooks/scratch/<your-name>/` (not reviewed, but do not commit data).
