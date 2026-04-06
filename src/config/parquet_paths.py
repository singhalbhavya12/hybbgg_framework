"""
Centralized parquet file paths for Run 3 eras.
This file only contains path definitions - no analysis logic.

Update paths to point to your actual parquet file locations.
"""

# Run 3 eras
_ERAS = [
    '2022_preEE', '2022_postEE',
    '2023_preBPix', '2023_postBPix',
    '2024', '2025', '2026',
]

_BACKGROUND_PROCESSES = ['ggF', 'VBF', 'ttH', 'ZH', 'WH', 'qqZZ', 'ggZZ', 'Zjets']

_BASE_PATH = '/cern/server/path'  # TODO: update with actual base path

PARQUET_PATHS = {
    'signal_mc': {
        era: f'{_BASE_PATH}/mc/{era}/signal_hybbgg.parquet'
        for era in _ERAS
    },
    'background_mc': {
        era: {
            proc: f'{_BASE_PATH}/mc/{era}/background_{proc}.parquet'
            for proc in _BACKGROUND_PROCESSES
        }
        for era in _ERAS
    },
    'data': {
        era: f'{_BASE_PATH}/data/{era}/data.parquet'
        for era in _ERAS
    },
}