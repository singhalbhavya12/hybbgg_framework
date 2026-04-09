"""
Centralized parquet file paths for Run 3 eras (2022 + 2023).
This file only contains path definitions - no analysis logic.

Background MC & Data: central phys_b2g store
Signal MC (NMSSM X→YH): per-era user directories
"""

# ============================================================
# BACKGROUND MC PATHS
# ============================================================
# Base: /eos/cms/store/group/phys_b2g/HHbbgg/HiggsDNA_parquet/v3/
# Structure: Run3_{year}/sim/{sub_era}/{process}/nominal/NOTAG_merged.parquet

_BKG_BASE = '/eos/cms/store/group/phys_b2g/HHbbgg/HiggsDNA_parquet/v3'

# Map era key -> (year dir, sub-era dir)
_BKG_ERA_MAP = {
    '2022_preEE':    ('Run3_2022', 'preEE'),
    '2022_postEE':   ('Run3_2022', 'postEE'),
    '2023_preBPix':  ('Run3_2023', 'preBPix'),
    '2023_postBPix': ('Run3_2023', 'postBPix'),
}

# Background process directory names (as they appear on disk)
BACKGROUND_PROCESSES = [
    'GluGluHtoGG',
    'VBFHtoGG',
    'ttHtoGG',
    'VHtoGG',
    'bbHtoGG',
    'WminusH_Hto2G_Wto2Q_M-125',
    'WplusH_Hto2G_Wto2Q_M-125',
    'ZH_Hto2G_Zto2Q_M-125',
    'TTGG',
    'TTG-1Jets_PTG-100to200',
    'TTG-1Jets_PTG-200',
    'GGJets_MGG-40to80',
    'GGJets_MGG-80',
    'GJet_PT-20to40_DoubleEMEnriched_MGG-80',
    'GJet_PT-40_DoubleEMEnriched_MGG-80',
    'DDQCDGJets',
    'QCDPt30To40',
    'QCDPt30ToInf',
    'QCDPt40ToInf',
]

def _bkg_path(era: str, process: str) -> str:
    year_dir, sub_era = _BKG_ERA_MAP[era]
    return f'{_BKG_BASE}/{year_dir}/sim/{sub_era}/{process}/nominal/NOTAG_merged.parquet'

# ============================================================
# SIGNAL MC PATHS (NMSSM X → YH → bbγγ)
# ============================================================
# Each era has a different base directory and folder naming convention.
# All signal files are at: {base}/{folder_name}/nominal/NOTAG_merged.parquet

_SIGNAL_CONFIG = {
    '2022_preEE': {
        'base': '/eos/user/b/bsinghal/analysis/output/2022preEE/merged',
        'pattern': 'NMSSM-XtoYH-MX-{mx}-MY-{my}',  # e.g. NMSSM-XtoYH-MX-300-MY-100
    },
    '2022_postEE': {
        'base': '/eos/user/b/bartek/hhbbgg/systematics_v3/2022_postEE/merged',
        'pattern': 'NMSSM_X{mx}_Y{my}',  # e.g. NMSSM_X300_Y100
    },
    '2023_preBPix': {
        'base': '/eos/user/b/bsinghal/analysis/output/2023preBPix/merged',
        'pattern': 'NMSSM-XtoYH-MX-{mx}-MY-{my}',
    },
    '2023_postBPix': {
        'base': '/eos/user/b/bsahu/HiggsDNA_v3/HiggsDNA/output_23PostBPix/merged',
        'pattern': 'NMSSM_XtoYHto2B2G_MX-{mx}_MY-{my}',  # e.g. NMSSM_XtoYHto2B2G_MX-300_MY-100
    },
}

def get_signal_path(era: str, mx: int, my: int) -> str:
    """Get signal parquet path for a given era and mass point."""
    cfg = _SIGNAL_CONFIG[era]
    folder = cfg['pattern'].format(mx=mx, my=my)
    return f"{cfg['base']}/{folder}/nominal/NOTAG_merged.parquet"

# ============================================================
# DATA PATHS
# ============================================================
# 2022: preEE = EraC + EraD, postEE = EraE + EraF + EraG
# 2023: EraC + EraD (no preB/postBPix split for data)

_DATA_BASE = f'{_BKG_BASE}'

DATA_PATHS = {
    '2022_preEE': [
        f'{_DATA_BASE}/Run3_2022/data/DataC_2022_NOTAG_merged.parquet',
        f'{_DATA_BASE}/Run3_2022/data/DataD_2022_NOTAG_merged.parquet',
    ],
    '2022_postEE': [
        f'{_DATA_BASE}/Run3_2022/data/Data_EraE_NOTAG_merged.parquet',
        f'{_DATA_BASE}/Run3_2022/data/Data_EraF_NOTAG_merged.parquet',
        f'{_DATA_BASE}/Run3_2022/data/Data_EraG_NOTAG_merged.parquet',
    ],
    '2023_preBPix': [
        f'{_DATA_BASE}/Run3_2023/data/Data_EraC_NOTAG_merged.parquet',
    ],
    '2023_postBPix': [
        f'{_DATA_BASE}/Run3_2023/data/Data_EraD_NOTAG_merged.parquet',
    ],
}

# ============================================================
# AVAILABLE ERAS
# ============================================================
AVAILABLE_ERAS = list(_BKG_ERA_MAP.keys())

# ============================================================
# COMBINED PARQUET_PATHS DICT (for backward compatibility)
# ============================================================
PARQUET_PATHS = {
    'background_mc': {
        era: {
            proc: _bkg_path(era, proc)
            for proc in BACKGROUND_PROCESSES
        }
        for era in AVAILABLE_ERAS
    },
    'data': DATA_PATHS,
}