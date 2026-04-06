"""
Data loader supporting multiple years/eras with flexible parquet locations.
Now includes physics weighting (cross-section, branching ratio, luminosity).
"""
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.features.feature_engineering import HiggsAnalysisFeatures
from src.config.physics_properties import (
    get_lumi, get_signal_xsec, get_bkg_xsec, get_bkg_br
)


class MultiYearDataLoader:
    """Load training/validation data from multiple years/eras with physics weighting."""
    
    def __init__(self, parquet_paths: Dict, random_state: int = 42):
        """
        Args:
            parquet_paths: Dict with parquet file locations
            random_state: Random seed
        """
        self.parquet_paths = parquet_paths
        self.random_state = random_state
    
    def verify_paths(self) -> Dict[str, bool]:
        """Check if all parquet files exist."""
        status = {}
        
        for sample_type, years_dict in self.parquet_paths.items():
            for year, files in years_dict.items():
                if isinstance(files, dict):  # Multiple bkg processes
                    for process, path in files.items():
                        full_path = Path(path)
                        exists = full_path.exists()
                        status[f'{sample_type}_{year}_{process}'] = exists
                        if not exists:
                            print(f"⚠️  Missing: {sample_type}/{year}/{process}")
                        else:
                            print(f"✓ Found: {sample_type}/{year}/{process}")
                else:  # Single file
                    full_path = Path(files)
                    exists = full_path.exists()
                    status[f'{sample_type}_{year}'] = exists
                    if not exists:
                        print(f"⚠️  Missing: {sample_type}/{year}")
                    else:
                        print(f"✓ Found: {sample_type}/{year}")
        
        return status
    
    def load_mc_sample_year(self,
                           sample_type: str,
                           year: str,
                           feature_columns: List[str],
                           apply_physics_weights: bool = True,
                           add_engineered_features: bool = True,
                           background_processes: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load MC sample for specific year with physics weighting.
        
        Args:
            sample_type: 'signal_mc' or 'background_mc'
            year: Year/era
            feature_columns: Columns to load
            apply_physics_weights: Whether to apply cross-section * luminosity weights
            add_engineered_features: Whether to compute derived features
            background_processes: List of bkg processes to load (if None, load all)
            
        Returns:
            DataFrame with label, weight, year, process columns
        """
        all_dfs = []
        
        if sample_type == 'background_mc':
            # Handle multiple background processes
            files_dict = self.parquet_paths[sample_type][year]
            
            if background_processes is None:
                background_processes = list(files_dict.keys())
            
            for process in background_processes:
                if process not in files_dict:
                    print(f"⚠️  Process {process} not available for {year}")
                    continue
                
                path = files_dict[process]
                print(f"Loading {sample_type}/{process} for {year} from {path}...")
                
                try:
                    df = pd.read_parquet(path)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    continue
                
                df['label'] = 0  # Background
                df['year'] = year
                df['process'] = process
                
                # Ensure weight column exists
                if 'weight' not in df.columns:
                    df['weight'] = 1.0
                
                # Apply physics weights if requested
                if apply_physics_weights:
                    xsec = get_bkg_xsec(year, process)
                    br = get_bkg_br(year, process)
                    lumi = get_lumi(year)
                    
                    # weight = (xsec * BR * lumi) / num_events
                    # But we keep event weights as-is and scale by (xsec * BR * lumi)
                    physics_weight = xsec * br * lumi / 1000.0  # Convert fb to pb
                    df['weight'] *= physics_weight
                    
                    print(f"  Applied physics weight: xsec={xsec:.4f} pb, BR={br:.6f}, lumi={lumi:.1f} fb")
                
                if add_engineered_features:
                    df = HiggsAnalysisFeatures(df).add_all_features()
                
                print(f"  Loaded {len(df)} events for {process}")
                all_dfs.append(df)
        
        else:
            # Signal or single background file
            path = self.parquet_paths[sample_type][year]
            print(f"Loading {sample_type} for {year} from {path}...")
            
            try:
                df = pd.read_parquet(path)
            except Exception as e:
                print(f"Error loading {path}: {e}")
                return pd.DataFrame()
            
            label = 1 if 'signal' in sample_type else 0
            df['label'] = label
            df['year'] = year
            df['process'] = 'signal' if 'signal' in sample_type else 'background'
            
            if 'weight' not in df.columns:
                df['weight'] = 1.0
            
            # Apply physics weights for signal
            if apply_physics_weights and 'signal' in sample_type:
                xsec = get_signal_xsec(year)
                lumi = get_lumi(year)
                physics_weight = xsec * lumi / 1000.0
                df['weight'] *= physics_weight
                print(f"  Applied physics weight: xsec={xsec:.4f} pb, lumi={lumi:.1f} fb")
            
            if add_engineered_features:
                df = HiggsAnalysisFeatures(df).add_all_features()
            
            print(f"  Loaded {len(df)} events")
            all_dfs.append(df)
        
        if not all_dfs:
            return pd.DataFrame()
        
        return pd.concat(all_dfs, ignore_index=True)
    
    def combine_years_mc(self,
                        years: List[str],
                        feature_columns: List[str],
                        apply_physics_weights: bool = True,
                        add_engineered_features: bool = True,
                        background_processes: Optional[List[str]] = None) -> pd.DataFrame:
        """Load and combine signal + background for multiple years."""
        all_dfs = []
        
        for year in years:
            print(f"\n{'='*70}")
            print(f"Loading MC for {year}")
            print(f"{'='*70}")
            
            signal_df = self.load_mc_sample_year(
                'signal_mc', year, feature_columns, 
                apply_physics_weights, add_engineered_features
            )
            bkg_df = self.load_mc_sample_year(
                'background_mc', year, feature_columns,
                apply_physics_weights, add_engineered_features,
                background_processes
            )
            
            if len(signal_df) > 0:
                all_dfs.append(signal_df)
            if len(bkg_df) > 0:
                all_dfs.append(bkg_df)
        
        combined_mc = pd.concat(all_dfs, ignore_index=True)
        
        # Handle NaN/Inf
        combined_mc.replace([np.inf, -np.inf], np.nan, inplace=True)
        initial_len = len(combined_mc)
        combined_mc = combined_mc.dropna()
        removed = initial_len - len(combined_mc)
        
        if removed > 0:
            print(f"\nRemoved {removed} events with NaN/Inf")
        
        return combined_mc