"""
Main configuration file for NMSSM HY -> bbγγ analysis (Run 3).
Imports paths and physics properties from separate modules.
"""
from pathlib import Path
from src.config.parquet_paths import (
    PARQUET_PATHS, AVAILABLE_ERAS, BACKGROUND_PROCESSES as BKG_PROCESS_LIST,
    get_signal_path,
)
from src.config.physics_info import (
    LUMINOSITY, SIGNAL, BACKGROUNDS,
    get_lumi, get_signal_xsec, get_bkg_xsec, get_bkg_br
)

# ============================================================
# OUTPUT DIRECTORY
# ============================================================
OUTPUT_DIR = Path("data/output")

# ============================================================
# ERAS TO PROCESS (Run 3)
# ============================================================
# Imported from parquet_paths: AVAILABLE_ERAS
# Currently: ['2022_preEE', '2022_postEE', '2023_preBPix', '2023_postBPix']

# Keep backward-compatible alias
AVAILABLE_YEARS = AVAILABLE_ERAS

# ============================================================
# FEATURE COLUMNS
# ============================================================
FEATURE_COLUMNS = [
    'm_yy', 'pt_yy', 'pt_y1', 'pt_y2', 'dPhi_yy', 'dEta_yy', 'dR_yy',
    'm_jj', 'pt_jj', 'pt_j1', 'pt_j2', 'dPhi_jj', 'dEta_jj', 'dR_jj',
]

# ============================================================
# TRAINING PARAMETERS
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1

BDT_PARAMS = {
    'n_estimators': 150,
    'max_depth': 5,
    'learning_rate': 0.1,
    'subsample': 0.8,
}

# ============================================================
# BACKGROUND PROCESSES TO USE
# ============================================================
# By default use all available backgrounds per era
BACKGROUND_PROCESSES = {
    era: list(BACKGROUNDS[era].keys()) for era in AVAILABLE_ERAS
}