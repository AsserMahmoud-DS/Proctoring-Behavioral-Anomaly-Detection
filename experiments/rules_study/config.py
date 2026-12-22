"""Paths and fixed parameters for the rules study."""

from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
NORMAL_DIR = DATASET_DIR / "normal"
MIXED_DIR = DATASET_DIR / "mixed"

REPORTS_DIR = EXPERIMENT_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"
SPLIT_PATH = EXPERIMENT_DIR / "split.json"

# Same windowing as experiment 1 / the deployed service.
CHUNK_SIZE = 50
STEP_SIZE = 25
CHEATING_THRESHOLD = 0.5

# Gap rule: tau is the GAP_PERCENTILE of the per-window max inter-event gap
# over *val normal* windows. Sensitivity sweep is reported, never used to refit.
GAP_PERCENTILE = 95.0
GAP_SWEEP_PERCENTILES = (90.0, 95.0, 97.5, 99.0)

N_BOOTSTRAP = 2000
RANDOM_STATE = 42
