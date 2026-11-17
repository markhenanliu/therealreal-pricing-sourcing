# Contributing

## Workflow

1. Pull the latest `main`: `git checkout main && git pull`
2. Create a branch named after your track and task: `git checkout -b trackB/hedonic-baseline`
3. Commit small, focused changes with clear messages (`Add OLS hedonic baseline with month fixed effects`).
4. Push and open a pull request (PR) into `main`. Describe what changed and paste key numbers or a chart.
5. One teammate reviews and approves; the author merges (squash merge).

`main` should always run: anyone can clone it and run notebooks 01 → 07 in order.

## Rules

- **Never commit data** (`*.parquet`, `*.csv`, `*.pkl`) or course PDFs. `.gitignore` and the large-file hook guard against it; don't override them.
- Put functions used by more than one notebook in `src/trr/` and add a quick test in `tests/` when the logic is non-trivial (cleaning rules, feature extraction).
- Restart and run a notebook top-to-bottom before opening a PR.
- Charts for the deck go to `reports/figures/` via `trr.plotting.save_fig` with descriptive names (`05_chanel_price_index.png`).
- Record decisions that change the plan in the decision log at the bottom of `docs/PROPOSAL.md`.

## Style

- Python 3.11+, formatted and linted by `ruff` (runs automatically through `pre-commit`).
- Use the paths in `trr.config` instead of hard-coded file paths, so code runs on every machine.
- Spell out abbreviations the first time they appear in a notebook or slide.
