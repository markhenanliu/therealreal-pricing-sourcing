#!/usr/bin/env bash
# Reproduce every result from the raw data: run notebooks 01-07 in dependency order, then the tests.
#
#   bash scripts/run_all.sh            # about 11 minutes on a laptop
#
# Needs the three raw files in data/raw/ (see data/README.md) and the environment from
# environment.yml or `pip install -e ".[dev]"`. Tables go to data/interim/ and data/processed/,
# summary tables and figures to reports/. Executed copies of the notebooks, with outputs, go to
# build/notebooks/ (git-ignored); the notebooks in notebooks/ are left unchanged.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/build/notebooks"

# Order matters: 06 runs before 05 so that 05's join check against 06 is not skipped.
NOTEBOOKS=(
  02_data_quality        # clean table and broken crawl window
  03_title_features      # brand recovery and title attributes
  06_sell_metrics        # days on market and markdowns
  04_hedonic_model       # pricing models on the Jul-Oct 2026 holdout (about 5 min)
  05_price_indices       # brand x category indices, 200 bootstrap refits (about 2.5 min)
  07_sourcing_scorecard  # scorecard, needs 05 and 06
  01_exploration         # exploratory charts, needs 02
)

shopt -s nullglob
raw=(data/raw/part-*.parquet)
if [ "${#raw[@]}" -ne 3 ]; then
  echo "Expected 3 raw files in data/raw/ (part-00/01/02.parquet), found ${#raw[@]}. See data/README.md." >&2
  exit 1
fi
command -v jupyter >/dev/null || { echo "jupyter not found: activate the trr environment first." >&2; exit 1; }

# Works whether or not the package is installed with pip install -e .
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

start=$SECONDS
for nb in "${NOTEBOOKS[@]}"; do
  t0=$SECONDS
  printf '%-24s ' "$nb"
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output-dir "$OUT" "notebooks/$nb.ipynb" --log-level=WARN
  echo "done in $((SECONDS - t0))s"
done

echo "Notebooks finished in $(((SECONDS - start) / 60)) min; executed copies in build/notebooks/"
python -m pytest -q
