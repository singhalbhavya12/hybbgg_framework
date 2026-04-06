"""
Load training/validation/test data from parquet files.
Handle weights properly for MC vs Data.
"""
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
from sklearn.model_selection import train_test_split

from src.features.feature_engineering import HiggsAnalysisFeatures


class DataLoader:
    """Load and prepare data for BDT training."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
    
    def load_mc_samples(self,
                       signal_path: str,
                       background_path: str,
                       feature_columns: List[str],
                       add_engineered_features: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load signal and background MC samples.
        
        Args:
            signal_path: Path to signal parquet
            background_path: Path to background parquet
            feature_columns: Columns to use for training
            add_engineered_features: Whether to add derived features
            
        Returns:
            (signal_df, background_df) with label and weight columns
        """
        print(f"Loading signal from {signal_path}...")
        signal_df = pd.read_parquet(signal_path)
        
        print(f"Loading background from {background_path}...")
        bkg_df = pd.read_parquet(background_path)
        
        # Add engineered features if requested
        if add_engineered_features:
            print("Adding engineered features...")
            signal_df = HiggsAnalysisFeatures(signal_df).add_all_features()
            bkg_df = HiggsAnalysisFeatures(bkg_df).add_all_features()
        
        # Add labels
        signal_df['label'] = 1
        bkg_df['label'] = 0
        
        # Ensure weight column exists
        if 'weight' not in signal_df.columns:
            signal_df['weight'] = 1.0
        if 'weight' not in bkg_df.columns:
            bkg_df['weight'] = 1.0
        
        # Verify all feature columns exist
        missing_signal = [col for col in feature_columns if col not in signal_df.columns]
        missing_bkg = [col for col in feature_columns if col not in bkg_df.columns]
        
        if missing_signal:
            raise ValueError(f"Missing signal columns: {missing_signal}")
        if missing_bkg:
            raise ValueError(f"Missing background columns: {missing_bkg}")
        
        print(f"Signal: {len(signal_df)} events, weight sum: {signal_df['weight'].sum():.6f}")
        print(f"Background: {len(bkg_df)} events, weight sum: {bkg_df['weight'].sum():.6f}")
        
        return signal_df, bkg_df
    
    def load_data(self, data_path: str, feature_columns: List[str],
                  add_engineered_features: bool = True) -> pd.DataFrame:
        """
        Load data sample (for inference).
        
        Args:
            data_path: Path to data parquet
            feature_columns: Columns to use
            add_engineered_features: Whether to add derived features
            
        Returns:
            Data DataFrame with label=-1 and weight=1
        """
        print(f"Loading data from {data_path}...")
        data_df = pd.read_parquet(data_path)
        
        if add_engineered_features:
            print("Adding engineered features...")
            data_df = HiggsAnalysisFeatures(data_df).add_all_features()
        
        data_df['label'] = -1  # Mark as data
        
        # Data should have weight=1
        if 'weight' not in data_df.columns:
            data_df['weight'] = 1.0
        
        # Verify all feature columns exist
        missing = [col for col in feature_columns if col not in data_df.columns]
        if missing:
            raise ValueError(f"Missing data columns: {missing}")
        
        print(f"Data: {len(data_df)} events")
        
        return data_df
    
    def combine_mc(self, signal_df: pd.DataFrame, 
                   bkg_df: pd.DataFrame) -> pd.DataFrame:
        """Combine signal and background into single training dataset."""
        mc_df = pd.concat([signal_df, bkg_df], ignore_index=True)
        
        # Check for NaN/Inf
        initial_len = len(mc_df)
        mc_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        mc_df = mc_df.dropna()
        removed = initial_len - len(mc_df)
        
        if removed > 0:
            print(f"Removed {removed} events with NaN/Inf values")
        
        return mc_df
    
    def prepare_training_data(self,
                            mc_df: pd.DataFrame,
                            feature_columns: List[str],
                            test_size: float = 0.2,
                            val_size: float = 0.1,
                            normalize_weights: str = 'balanced') -> Dict:
        """
        Prepare train/val/test splits with proper weight handling.
        
        Args:
            mc_df: Combined MC dataframe with label and weight
            feature_columns: Features to use for training
            test_size: Fraction for test set
            val_size: Fraction for validation (of remaining after test)
            normalize_weights: How to normalize weights
                - 'none': Use weights as-is
                - 'balanced': Scale so signal/bkg have equal weight
                - 'normalized': Scale total to 1.0
                
        Returns:
            Dict with train/val/test datasets and metadata
        """
        print(f"\nPreparing training data...")
        print(f"Total MC events: {len(mc_df)}")
        print(f"Feature columns: {len(feature_columns)}")
        
        # Split into train+val and test
        train_val_df, test_df = train_test_split(
            mc_df, test_size=test_size, random_state=self.random_state,
            stratify=mc_df['label']
        )
        
        # Split train+val into train and validation
        val_size_adj = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size_adj, random_state=self.random_state,
            stratify=train_val_df['label']
        )
        
        # Handle weights
        if normalize_weights == 'balanced':
            # Scale so signal and background have equal total weight
            s_weight_train = train_df[train_df['label']==1]['weight'].sum()
            b_weight_train = train_df[train_df['label']==0]['weight'].sum()
            
            if s_weight_train > 0 and b_weight_train > 0:
                scale_signal = b_weight_train / s_weight_train
                train_df = train_df.copy()
                train_df.loc[train_df['label']==1, 'weight'] *= scale_signal
                print(f"Balanced weights: scaled signal by {scale_signal:.4f}")
        
        elif normalize_weights == 'normalized':
            total_weight = train_df['weight'].sum()
            train_df = train_df.copy()
            train_df['weight'] /= total_weight
        
        # Prepare numpy arrays
        def prepare_split(df):
            X = df[feature_columns].values
            y = df['label'].values
            w = df['weight'].values
            return X, y, w
        
        X_train, y_train, w_train = prepare_split(train_df)
        X_val, y_val, w_val = prepare_split(val_df)
        X_test, y_test, w_test = prepare_split(test_df)
        
        print(f"Train: {len(train_df)} events")
        print(f"Val: {len(val_df)} events")
        print(f"Test: {len(test_df)} events")
        print(f"Signal/Background ratio (train): {(y_train==1).sum()}/{(y_train==0).sum()}")
        
        return {
            'train': {'X': X_train, 'y': y_train, 'w': w_train, 'df': train_df},
            'val': {'X': X_val, 'y': y_val, 'w': w_val, 'df': val_df},
            'test': {'X': X_test, 'y': y_test, 'w': w_test, 'df': test_df},
            'feature_columns': feature_columns,
        }