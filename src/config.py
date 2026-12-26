"""Central configuration: paths, dataset provenance, and model hyper-parameters.

Everything the pipeline needs in one place so the whole run is reproducible
from a single `python -m src.run_all` command.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Repo layout
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = REPO_ROOT / "docs"
DOCS_ASSETS_DIR = DOCS_DIR / "assets"

# --------------------------------------------------------------------------- #
# Dataset provenance (public, UCI Machine Learning Repository)
# --------------------------------------------------------------------------- #
DATASET_NAME = "Online Retail II"
DATASET_DOI = "10.24432/C5CG6D"
DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATASET_LICENCE = (
    "UCI Machine Learning Repository; check source licence before redistribution."
)
RAW_ZIP = DATA_RAW_DIR / "online+retail+ii.zip"
RAW_XLSX = DATA_RAW_DIR / "online_retail_II.xlsx"

# --------------------------------------------------------------------------- #
# Temporal scope
# --------------------------------------------------------------------------- #
# Monday-start weekly grid, matching the brief: 2010-01-04 .. 2011-12-04.
GRID_START = "2010-01-04"  # a Monday
GRID_END = "2011-12-04"    # a Sunday -> last full Monday-start week is 2011-11-28
SELECTION_YEAR = 2010       # top-20 SKUs chosen from 2010 only (no 2011 outcomes)
FORECAST_HORIZON = 4        # weeks ahead

# Rolling-origin backtest: last 12 eligible weekly origins in 2011.
N_BACKTEST_ORIGINS = 12

# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
SEED = 42

# --------------------------------------------------------------------------- #
# Model hyper-parameters
# --------------------------------------------------------------------------- #
LIGHTGBM_PARAMS = {
    "objective": "quantile",      # alpha chosen per model (0.5 / 0.1 / 0.9)
    "metric": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
    "n_estimators": 300,
    "verbosity": -1,
    "random_state": SEED,
    "deterministic": True,
    "force_row_wise": True,       # faster on the small, wide training set
}

# Lag windows used as LightGBM features (weeks before the forecast origin).
LAG_WINDOWS = (1, 2, 3, 4, 8, 12, 26, 52)
# Rolling mean / std windows (weeks).
ROLLING_WINDOWS = (4, 8, 13)

# --------------------------------------------------------------------------- #
# Illustrative cost assumptions (NOT client data — see DATA_NOTES.md)
# --------------------------------------------------------------------------- #
UNDERAGE_RATE = 0.40   # stockout cost as a fraction of median unit price
OVERAGE_RATE = 0.15    # leftover/holding cost as a fraction of median unit price
OVERAGE_SENSITIVITY = (0.05, 0.15, 0.30)  # sensitivity grid, underage fixed
