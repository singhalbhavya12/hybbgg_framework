"""
Centralized parquet file paths from CERN server.
This file only contains path definitions - no analysis logic.
"""

PARQUET_PATHS = {
    'signal_mc': {
        '2016': '/cern/server/path/mc/2016/signal_hhbbgg.parquet',
        '2017': '/cern/server/path/mc/2017/signal_hhbbgg.parquet',
        '2018': '/cern/server/path/mc/2018/signal_hhbbgg.parquet',
    },
    'background_mc': {
        '2016': {
            'ggF': '/cern/server/path/mc/2016/background_ggF.parquet',
            'VBF': '/cern/server/path/mc/2016/background_VBF.parquet',
            'ttH': '/cern/server/path/mc/2016/background_ttH.parquet',
            'ZH': '/cern/server/path/mc/2016/background_ZH.parquet',
            'WH': '/cern/server/path/mc/2016/background_WH.parquet',
            'qqZZ': '/cern/server/path/mc/2016/background_qqZZ.parquet',
            'ggZZ': '/cern/server/path/mc/2016/background_ggZZ.parquet',
            'Zjets': '/cern/server/path/mc/2016/background_Zjets.parquet',
        },
        '2017': {
            'ggF': '/cern/server/path/mc/2017/background_ggF.parquet',
            'VBF': '/cern/server/path/mc/2017/background_VBF.parquet',
            'ttH': '/cern/server/path/mc/2017/background_ttH.parquet',
            'ZH': '/cern/server/path/mc/2017/background_ZH.parquet',
            'WH': '/cern/server/path/mc/2017/background_WH.parquet',
            'qqZZ': '/cern/server/path/mc/2017/background_qqZZ.parquet',
            'ggZZ': '/cern/server/path/mc/2017/background_ggZZ.parquet',
            'Zjets': '/cern/server/path/mc/2017/background_Zjets.parquet',
        },
        '2018': {
            'ggF': '/cern/server/path/mc/2018/background_ggF.parquet',
            'VBF': '/cern/server/path/mc/2018/background_VBF.parquet',
            'ttH': '/cern/server/path/mc/2018/background_ttH.parquet',
            'ZH': '/cern/server/path/mc/2018/background_ZH.parquet',
            'WH': '/cern/server/path/mc/2018/background_WH.parquet',
            'qqZZ': '/cern/server/path/mc/2018/background_qqZZ.parquet',
            'ggZZ': '/cern/server/path/mc/2018/background_ggZZ.parquet',
            'Zjets': '/cern/server/path/mc/2018/background_Zjets.parquet',
        },
    },
    'data': {
        '2016': '/cern/server/path/data/2016/data.parquet',
        '2017': '/cern/server/path/data/2017/data.parquet',
        '2018': '/cern/server/path/data/2018/data.parquet',
    }
}