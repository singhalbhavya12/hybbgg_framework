"""
Validate weight normalization across signal, background, and data.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple


class WeightValidator:
    """Validate event weights for ML training."""
    
    def __init__(self):
        self.samples = {}  # name -> (df, label)
        
    def add_sample(self, name: str, filepath: str, label: int):
        """
        Load sample.
        
        Args:
            name: Sample name (e.g., 'signal_mc', 'background_mc', 'data')
            filepath: Path to parquet file
            label: Class label (1=signal, 0=background)
        """
        df = pd.read_parquet(filepath)
        self.samples[name] = (df, label)
        print(f"Loaded {name}: {len(df)} events")
    
    def validate_weights(self, sample_name: str) -> Dict:
        """Validate single sample weights."""
        df, label = self.samples[sample_name]
        
        if 'weight' not in df.columns:
            print(f"WARNING: {sample_name} has no weight column, assuming weight=1")
            weights = np.ones(len(df))
        else:
            weights = df['weight'].values
        
        return {
            'sample': sample_name,
            'label': label,
            'n_events': len(df),
            'weight_sum': weights.sum(),
            'weight_sum_abs': np.abs(weights).sum(),
            'weight_mean': weights.mean(),
            'weight_std': weights.std(),
            'weight_min': weights.min(),
            'weight_max': weights.max(),
            'n_negative': (weights < 0).sum(),
            'n_zero': (weights == 0).sum(),
        }
    
    def validate_all(self) -> pd.DataFrame:
        """Validate all loaded samples."""
        results = []
        for sample_name in self.samples:
            results.append(self.validate_weights(sample_name))
        
        return pd.DataFrame(results)
    
    def check_normalization(self, 
                           signal_name: str, 
                           bkg_name: str,
                           data_name: str = None) -> Dict:
        """
        Check weight normalization for training.
        
        Returns recommendations for weight handling.
        """
        signal_df, _ = self.samples[signal_name]
        bkg_df, _ = self.samples[bkg_name]
        
        signal_w = signal_df['weight'].sum() if 'weight' in signal_df.columns else len(signal_df)
        bkg_w = bkg_df['weight'].sum() if 'weight' in bkg_df.columns else len(bkg_df)
        
        print(f"\n{'='*70}")
        print("WEIGHT NORMALIZATION CHECK")
        print(f"{'='*70}")
        print(f"\nSignal weight sum: {signal_w:.6f}")
        print(f"Background weight sum: {bkg_w:.6f}")
        print(f"Total: {signal_w + bkg_w:.6f}")
        print(f"Signal/(Signal+Bkg): {signal_w/(signal_w+bkg_w):.4f}")
        
        # Check for issues
        issues = []
        
        if signal_w < 0 or bkg_w < 0:
            issues.append("⚠️  Negative weights detected! Check for NLO reweighting.")
        
        if signal_w == 0 or bkg_w == 0:
            issues.append("⚠️  Zero total weight for a sample!")
        
        # Recommendation
        print(f"\n{'='*70}")
        print("RECOMMENDATIONS FOR TRAINING:")
        print(f"{'='*70}")
        
        if issues:
            for issue in issues:
                print(issue)
        
        print("\nOption A (RECOMMENDED): Keep absolute weights")
        print("  - Use weights as-is from MC generators")
        print("  - Let BDT handle relative importances")
        print(f"  - Signal weight: {signal_w:.6f}, Bkg weight: {bkg_w:.6f}")
        
        print("\nOption B: Normalize each class to 1.0")
        s_norm = signal_w / signal_w if signal_w > 0 else 1.0
        b_norm = bkg_w / bkg_w if bkg_w > 0 else 1.0
        print(f"  - Signal weights × {1/signal_w:.6e}")
        print(f"  - Background weights × {1/bkg_w:.6e}")
        
        print("\nOption C: Balance signal/background to equal weight")
        balance_factor = bkg_w / signal_w if signal_w > 0 else 1.0
        print(f"  - Signal weights × {balance_factor:.6f}")
        print(f"  - Background weights × 1.0")
        
        if data_name and data_name in self.samples:
            data_df, _ = self.samples[data_name]
            data_w = data_df['weight'].sum() if 'weight' in data_df.columns else len(data_df)
            print(f"\nDATA:")
            print(f"  Total weight: {data_w:.6f}")
            print(f"  Should have weight=1 for each event")
        
        print(f"\n{'='*70}\n")


# Example usage
if __name__ == "__main__":
    validator = WeightValidator()
    
    validator.add_sample('signal_mc', 'data/parquet/signal_mc.parquet', label=1)
    validator.add_sample('background_mc', 'data/parquet/background_mc.parquet', label=0)
    validator.add_sample('data', 'data/parquet/data.parquet', label=-1)
    
    print(validator.validate_all().to_string())
    validator.check_normalization('signal_mc', 'background_mc', 'data')