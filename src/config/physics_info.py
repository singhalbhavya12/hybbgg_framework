"""
Physics properties: cross-sections, branching ratios, luminosity.
These are used for proper event weighting.

Analysis: NMSSM HY -> bbγγ at 13.6 TeV (Run 3)
"""

# ============================================================
# LUMINOSITY (in fb^-1) — Run 3 eras
# ============================================================
LUMINOSITY = {
    '2022_preEE':    7.98,   # fb^-1 (placeholder — update with final value)
    '2022_postEE':  26.67,   # fb^-1 (placeholder — update with final value)
    '2023_preBPix': 17.79,   # fb^-1 (placeholder — update with final value)
    '2023_postBPix': 9.53,   # fb^-1 (placeholder — update with final value)
    '2024':          0.0,    # fb^-1 (TODO: update when available)
    '2025':          0.0,    # fb^-1 (TODO: data-taking in progress)
    '2026':          0.0,    # fb^-1 (TODO: future)
}

# ============================================================
# SIGNAL PROCESS — NMSSM HY -> bbγγ
# ============================================================
SIGNAL = {
    'name': 'HY->bbgg (NMSSM)',
    'processes': {
        'ggF': {  # gluon fusion
            'xsec': 0.0,       # pb (at 13.6 TeV) — TODO: set NMSSM signal xsec
            'br_hbb': 0.5824,  # BR(H->bb) — update for NMSSM if different
            'br_hgg': 0.00228, # BR(H->γγ) — update for NMSSM if different
            'efficiency': 1.0,
            'scale_factor': 1.0,
        }
    }
}

# ============================================================
# BACKGROUND PROCESSES (at 13.6 TeV)
# Cross-sections are placeholders — update with Run 3 values
# ============================================================
_BACKGROUNDS_COMMON = {
    'ggF': {
        'name': 'Higgs ggF (non-HY)',
        'xsec': 52.23,    # pb (13.6 TeV placeholder)
        'br': 1.0,
        'notes': 'Single Higgs ggF background'
    },
    'VBF': {
        'name': 'Higgs VBF',
        'xsec': 4.078,    # pb (13.6 TeV placeholder)
        'br': 1.0,
        'notes': 'Vector Boson Fusion'
    },
    'ttH': {
        'name': 'Higgs ttH',
        'xsec': 0.5638,   # pb (13.6 TeV placeholder)
        'br': 1.0,
        'notes': 'ttH production'
    },
    'ZH': {
        'name': 'Higgs ZH',
        'xsec': 0.8079,   # pb (13.6 TeV placeholder)
        'br': 1.0,
        'notes': 'ZH production'
    },
    'WH': {
        'name': 'Higgs WH',
        'xsec': 1.457,    # pb (13.6 TeV placeholder)
        'br': 1.0,
        'notes': 'WH production'
    },
    'qqZZ': {
        'name': 'ZZ irreducible background',
        'xsec': 1.396,    # pb (placeholder — update for 13.6 TeV)
        'br': 0.04672,
        'notes': 'Irreducible 4-lepton background'
    },
    'ggZZ': {
        'name': 'gg->ZZ (loop)',
        'xsec': 0.03682,  # pb (placeholder — update for 13.6 TeV)
        'br': 0.04672,
        'notes': 'Gluon-induced ZZ'
    },
    'Zjets': {
        'name': 'Z+jets',
        'xsec': 6077.0,   # pb (placeholder — update for 13.6 TeV)
        'br': 0.1,
        'notes': 'Z+jets, filtered'
    },
}

# Same cross-sections for all Run 3 eras (same sqrt(s) = 13.6 TeV)
BACKGROUNDS = {era: dict(_BACKGROUNDS_COMMON) for era in LUMINOSITY}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_lumi(era: str) -> float:
    """Get luminosity for era in fb^-1."""
    return LUMINOSITY.get(era, 0.0)

def get_signal_xsec(era: str = None) -> float:
    """Get signal cross-section."""
    return SIGNAL['processes']['ggF']['xsec']

def get_bkg_xsec(era: str, process: str) -> float:
    """Get background cross-section for process and era."""
    return BACKGROUNDS.get(era, {}).get(process, {}).get('xsec', 0.0)

def get_bkg_br(era: str, process: str) -> float:
    """Get background branching ratio."""
    return BACKGROUNDS.get(era, {}).get(process, {}).get('br', 1.0)