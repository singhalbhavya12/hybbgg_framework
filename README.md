# HH→bbγγ Analysis Framework

A machine learning framework for the **HH→bbγγ** (di-Higgs to bb + diphoton) search using LHC Run 2 data (2016–2018). It trains a Boosted Decision Tree (BDT) classifier to separate signal from backgrounds using kinematic features derived from Parquet files.

## Project Structure

```
hybbgg_framework/
├── src/
│   ├── config.py                  # Central configuration (features, BDT params, splits)
│   ├── config/
│   │   ├── parquet_paths.py       # Per-year input file paths
│   │   └── phyiscs_info.py        # Luminosities, cross-sections, branching ratios
│   ├── exploratory/
│   │   ├── inspect_parquets.py    # Parquet file inspection and validation
│   │   └── weight_validation.py   # Weight distribution checks and normalization
│   ├── features/
│   │   └── feature_engineering.py # Diphoton and dijet kinematic feature computation
│   ├── training/
│   │   ├── data_loader.py         # Single-year data loading and train/val/test splitting
│   │   ├── data_loader_multi_year.py  # Multi-year loading with physics weighting
│   │   ├── bdt_trainer.py         # BDT training with StandardScaler and evaluation
│   │   ├── inference.py           # Model inference on new data
│   │   ├── hyperparameter_optimization.py  # Grid search and Bayesian optimization
│   │   └── validation_analysis.py # Validation curves and overfitting detection
│   └── utils/
│       ├── plotting.py            # ROC curves, BDT scores, feature importances, etc.
│       └── root_writer.py         # DataFrame to ROOT TTree conversion via uproot
├── scripts/
│   └── run_training.py            # Main CLI entry point for training and inference
├── notebooks/
│   ├── exploratory_analysis.ipynb
│   ├── training.ipynb
│   └── hyperparamter_optimization.ipynb
├── data/
│   ├── parquet/                   # Input Parquet files
│   └── output/                    # Trained models and results
├── requirements.txt
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

### Dependencies

- **ML / Scientific**: scikit-learn, scipy, scikit-optimize, numpy, pandas
- **HEP Tools**: uproot, awkward, pyarrow
- **Visualization**: matplotlib, seaborn
- **Notebooks**: jupyter

## Usage

### Training

```bash
# Full pipeline (train + inference)
python scripts/run_training.py --full --data 2016 2017 2018

# Train only
python scripts/run_training.py --train --data 2017 2018

# Custom BDT hyperparameters
python scripts/run_training.py --train --n-estimators 200 --max-depth 6 --learning-rate 0.05

# Select specific backgrounds
python scripts/run_training.py --train --bkg ggF VBF ttH
```

### Inference

```bash
python scripts/run_training.py --inference --data 2016 2017 2018
```

### Path Validation

```bash
python scripts/run_training.py --check-paths
```

## Features

The BDT uses 14 kinematic variables:

- **Diphoton system**: m_yy, pt_yy, dR_yy, dPhi_yy, dEta_yy, ...
- **Dijet system**: m_jj, pt_jj, dR_jj, dPhi_jj, dEta_jj, ...

Feature engineering is applied on the fly from raw 4-momentum columns in the input Parquet files.
