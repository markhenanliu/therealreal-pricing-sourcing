"""Project paths and shared constants. Import these instead of hard-coding paths."""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = Path(os.environ.get("TRR_RAW_DIR", DATA_DIR / "raw"))
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"

# Feb-Apr 2026: missing days plus crawl-backfill spikes (see docs/PROPOSAL.md, section 2).
# PROVISIONAL: notebooks/02_data_quality.ipynb applies the broken-window rule and updates this.
BROKEN_WINDOW = (pd.Timestamp("2026-02-18"), pd.Timestamp("2026-04-04"))

# Words that appear in brand_slug for unbranded jewelry; not real brands.
GENERIC_BRAND_SLUGS = frozenset(
    {"ring", "earrings", "necklace", "bracelet", "pendant", "brooch", "charm", "cufflinks"}
)
