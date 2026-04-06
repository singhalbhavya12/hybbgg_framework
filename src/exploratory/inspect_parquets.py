"""
Inspect parquet file structure and validate data.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ParquetInspector:
    """Inspect parquet files from Higgs DNA output."""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.df = None
        
    def load_sample(self, n_rows: int = 10000) -> pd.DataFrame:
        """Load sample of parquet file."""
        self.df = pd.read_parquet(self.filepath, columns=None)
        if len(self.df) > n_rows:
            self.df = self.df.sample(n=n_rows, random_state=42)
        return self.df
    
    def inspect_structure(self) -> dict:
        """Get parquet file structure."""
        info = {
            'filepath': self.filepath,
            'num_rows': len(self.df),
            'columns': self.df.columns.tolist(),
            'dtypes': self.df.dtypes.to_dict(),
            'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024**2,
        }
        return info
    
    def inspect_weights(self) -> dict:
        """Inspect weight column."""
        if 'weight' not in self.df.columns:
            logger.warning("No 'weight' column found")
            return None
        
        weights = self.df['weight']
        return {
            'weight_sum': weights.sum(),
            'weight_mean': weights.mean(),
            'weight_std': weights.std(),
            'weight_min': weights.min(),
            'weight_max': weights.max(),
            'num_zero_weights': (weights == 0).sum(),
            'num_negative_weights': (weights < 0).sum(),
        }
    
    def print_summary(self):
        """Print comprehensive summary."""
        print(f"\n{'='*60}")
        print(f"File: {self.filepath}")
        print(f"{'='*60}")
        
        struct = self.inspect_structure()
        print(f"\nStructure:")
        print(f"  Rows: {struct['num_rows']:,}")
        print(f"  Columns: {len(struct['columns'])}")
        print(f"  Memory: {struct['memory_usage_mb']:.2f} MB")
        
        print(f"\nColumns ({len(struct['columns'])} total):")
        for col, dtype in struct['dtypes'].items():
            print(f"  - {col:<30} {str(dtype):<15}")
        
        weights_info = self.inspect_weights()
        if weights_info:
            print(f"\nWeights:")
            print(f"  Sum: {weights_info['weight_sum']:.6f}")
            print(f"  Mean: {weights_info['weight_mean']:.6f}")
            print(f"  Std: {weights_info['weight_std']:.6f}")
            print(f"  Range: [{weights_info['weight_min']:.6e}, {weights_info['weight_max']:.6e}]")
            print(f"  Zero weights: {weights_info['num_zero_weights']}")
            print(f"  Negative weights: {weights_info['num_negative_weights']}")


if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    parquet_files = [
        "data/parquet/signal_mc.parquet",
        "data/parquet/background_mc.parquet",
        "data/parquet/data.parquet",
    ]
    
    for filepath in parquet_files:
        if Path(filepath).exists():
            inspector = ParquetInspector(filepath)
            inspector.load_sample()
            inspector.print_summary()