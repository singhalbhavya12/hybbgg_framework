"""
Physics properties: cross-sections, branching ratios, luminosity.
These are used for proper event weighting.
"""

# ============================================================
# LUMINOSITY (in pb^-1)
# ============================================================
LUMINOSITY = {
    '2016': 35.9,   # fb^-1
    '2017': 41.5,   # fb^-1
    '2018': 59.7,   # fb^-1
}

# ============================================================
# SIGNAL PROCESS
# ============================================================
SIGNAL = {
    'name': 'HH->bbgg',
    'processes': {
        'ggF': {  # gluon fusion
            'xsec': 31.05,  # pb (at 13 TeV)
            'br_hbb': 0.5824,
            'br_hgg': 0.002270,
            'efficiency': 1.0,  # Relative to nominal
            'scale_factor': 1.0,
        }
    }
}

# ============================================================
# BACKGROUND PROCESSES
# ============================================================
BACKGROUNDS = {
    '2016': {
        'ggF': {
            'name': 'Higgs ggF (non-HH)',
            'xsec': 48.58,  # pb
            'br': 1.0,
            'notes': 'Single Higgs ggF background'
        },
        'VBF': {
            'name': 'Higgs VBF',
            'xsec': 3.782,  # pb
            'br': 1.0,
            'notes': 'Vector Boson Fusion'
        },
        'ttH': {
            'name': 'Higgs ttH',
            'xsec': 0.5071,  # pb
            'br': 1.0,
            'notes': 'ttH production'
        },
        'ZH': {
            'name': 'Higgs ZH',
            'xsec': 0.7612,  # pb
            'br': 1.0,
            'notes': 'ZH production'
        },
        'WH': {
            'name': 'Higgs WH',
            'xsec': 1.373,  # pb
            'br': 1.0,
            'notes': 'WH production'
        },
        'qqZZ': {
            'name': 'ZZ irreducible background',
            'xsec': 1.396,  # pb
            'br': 0.04672,  # BR(ZZ->4l or 2l2q, includes gg)
            'notes': 'Irreducible 4-lepton background'
        },
        'ggZZ': {
            'name': 'gg->ZZ (loop)',
            'xsec': 0.03682,  # pb
            'br': 0.04672,
            'notes': 'Gluon-induced ZZ'
        },
        'Zjets': {
            'name': 'Z+jets',
            'xsec': 6077.0,  # pb (inclusive)
            'br': 0.1,  # Approximate
            'notes': 'Z+jets, filtered'
        },
    },
    '2017': {
        'ggF': {'xsec': 48.58, 'br': 1.0},
        'VBF': {'xsec': 3.782, 'br': 1.0},
        'ttH': {'xsec': 0.5071, 'br': 1.0},
        'ZH': {'xsec': 0.7612, 'br': 1.0},
        'WH': {'xsec': 1.373, 'br': 1.0},
        'qqZZ': {'xsec': 1.396, 'br': 0.04672},
        'ggZZ': {'xsec': 0.03682, 'br': 0.04672},
        'Zjets': {'xsec': 6077.0, 'br': 0.1},
    },
    '2018': {
        'ggF': {'xsec': 48.58, 'br': 1.0},
        'VBF': {'xsec': 3.782, 'br': 1.0},
        'ttH': {'xsec': 0.5071, 'br': 1.0},
        'ZH': {'xsec': 0.7612, 'br': 1.0},
        'WH': {'xsec': 1.373, 'br': 1.0},
        'qqZZ': {'xsec': 1.396, 'br': 0.04672},
        'ggZZ': {'xsec': 0.03682, 'br': 0.04672},
        'Zjets': {'xsec': 6077.0, 'br': 0.1},
    },
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_lumi(year: str) -> float:
    """Get luminosity for year in fb^-1."""
    return LUMINOSITY.get(year, 0.0)

def get_signal_xsec(year: str = None) -> float:
    """Get signal cross-section."""
    return SIGNAL['processes']['ggF']['xsec']

def get_bkg_xsec(year: str, process: str) -> float:
    """Get background cross-section for process and year."""
    return BACKGROUNDS[year].get(process, {}).get('xsec', 0.0)

def get_bkg_br(year: str, process: str) -> float:
    """Get background branching ratio."""
    return BACKGROUNDS[year].get(process, {}).get('br', 1.0)