"""
Main configuration file - imports paths and physics properties from separate modules.
"""
from pathlib import Path
from src.config.parquet_paths import PARQUET_PATHS
from src.config.physics_properties import (
    LUMINOSITY, SIGNAL, BACKGROUNDS,
    get_lumi, get_signal_xsec, get_bkg_xsec, get_bkg_br
)

# ============================================================
# OUTPUT DIRECTORY
# ============================================================
OUTPUT_DIR = Path("data/output")

# ============================================================
# YEARS/ERAS TO PROCESS
# ============================================================
AVAILABLE_YEARS = ['2016', '2017', '2018']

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
# By default use all available backgrounds
BACKGROUND_PROCESSES = {
    '2016': list(BACKGROUNDS['2016'].keys()),
    '2017': list(BACKGROUNDS['2017'].keys()),
    '2018': list(BACKGROUNDS['2018'].keys()),
}