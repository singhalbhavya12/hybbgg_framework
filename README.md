# NMSSM HY→bbγγ Analysis Framework

A machine learning framework for the **NMSSM HY→bbγγ** search using LHC Run 3 data at √s = 13.6 TeV. Trains classifiers (currently BDT, designed to support DNN and other models) to separate signal from backgrounds using kinematic features derived from Parquet files.

## Project Structure

```
hybbgg_framework/
├── src/
│   ├── config.py                  # Central configuration (features, model params, splits)
│   ├── config/
│   │   ├── parquet_paths.py       # Per-era input file paths
│   │   └── physics_info.py        # Luminosities, cross-sections, branching ratios (13.6 TeV)
│   ├── exploratory/
│   │   ├── inspect_parquets.py    # Parquet file inspection and validation
│   │   └── weight_validation.py   # Weight distribution checks and normalization
│   ├── features/
│   │   └── feature_engineering.py # Diphoton and dijet kinematic feature computation
│   ├── training/
│   │   ├── base_trainer.py        # Abstract base class for all ML models
│   │   ├── bdt_trainer.py         # BDT training (GradientBoosting)
│   │   ├── data_loader.py         # Single-era data loading and train/val/test splitting
│   │   ├── data_loader_multi_year.py  # Multi-era loading with physics weighting
│   │   ├── inference.py           # Model-agnostic inference on new data
│   │   ├── hyperparameter_optimization.py  # Grid search and Bayesian optimization
│   │   └── validation_analysis.py # Validation curves and overfitting detection
│   └── utils/
│       ├── plotting.py            # ROC curves, score distributions, feature importances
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

## Run 3 Eras

| Era | Status |
|-----|--------|
| 2022_preEE | Available |
| 2022_postEE | Available |
| 2023_preBPix | Available |
| 2023_postBPix | Available |
| 2024 | Available |
| 2025 | Data-taking in progress |
| 2026 | Future |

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
python scripts/run_training.py --full --eras all

# Train on specific eras
python scripts/run_training.py --train --eras 2022_postEE 2023_preBPix

# Custom BDT hyperparameters
python scripts/run_training.py --train --n-estimators 200 --max-depth 6 --learning-rate 0.05

# Select specific backgrounds
python scripts/run_training.py --train --bkg ggF VBF ttH
```

### Inference

```bash
python scripts/run_training.py --inference --eras 2022_preEE 2022_postEE --model data/output/bdt_model.pkl
```

### Path Validation

```bash
python scripts/run_training.py --check-paths
```

## ML Model Architecture

The framework uses a **pluggable trainer design**:

- `BaseTrainer` — abstract interface that all models implement (`train`, `predict`, `save`, `load`)
- `BDTTrainer` — Gradient Boosted Decision Tree (current default)
- Adding a new model (e.g., DNN) only requires subclassing `BaseTrainer`

## Features

The classifier uses 14 kinematic variables:

- **Diphoton system**: m_yy, pt_yy, dR_yy, dPhi_yy, dEta_yy, ...
- **Dijet system**: m_jj, pt_jj, dR_jj, dPhi_jj, dEta_jj, ...

Feature engineering is applied on the fly from raw 4-momentum columns in the input Parquet files.
