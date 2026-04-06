"""
Write dataframe to ROOT file.
"""
import pandas as pd
import numpy as np
from typing import List, Optional

try:
    import uproot
    UPROOT_AVAILABLE = True
except ImportError:
    UPROOT_AVAILABLE = False
    print("WARNING: uproot not available. Install with: pip install uproot")


class ROOTWriter:
    """Write pandas DataFrame to ROOT file."""
    
    @staticmethod
    def write_dataframe(df: pd.DataFrame,
                       output_path: str,
                       tree_name: str = 'events',
                       columns: Optional[List[str]] = None,
                       compression: int = 9):
        """
        Write DataFrame to ROOT file.
        
        Args:
            df: DataFrame to write
            output_path: Path to output ROOT file
            tree_name: Name of ROOT tree
            columns: Specific columns to write (None = all)
            compression: Compression level (0-9)
        """
        if not UPROOT_AVAILABLE:
            raise ImportError("uproot not available")
        
        if columns is None:
            columns = df.columns.tolist()
        else:
            # Verify columns exist
            missing = [col for col in columns if col not in df.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")
        
        # Prepare data for ROOT
        # Convert to proper dtypes for ROOT
        data_dict = {}
        for col in columns:
            series = df[col]
            
            # Handle dtypes
            if pd.api.types.is_integer_dtype(series):
                data_dict[col] = series.astype(np.int32).values
            elif pd.api.types.is_float_dtype(series):
                data_dict[col] = series.astype(np.float32).values
            elif pd.api.types.is_bool_dtype(series):
                data_dict[col] = series.astype(np.bool_).values
            else:
                data_dict[col] = series.values
        
        # Write to ROOT
        with uproot.writing.identify.to_TTree(data_dict) as root_file:
            root_file[tree_name] = uproot.writing.identify.to_TTree(data_dict)
        
        # Use uproot3 API if available
        try:
            with uproot.recreate(output_path, compression=uproot.compression.ZLIB(compression)) as f:
                f[tree_name] = uproot.writing.identify.to_TTree(data_dict)
            print(f"Wrote {len(df)} events to {output_path}")
        except Exception as e:
            print(f"Error writing ROOT file: {e}")
            print("Consider using: pip install uproot awkward")


# Alternative: simple conversion using awkward arrays
def write_dataframe_simple(df: pd.DataFrame,
                          output_path: str,
                          tree_name: str = 'events'):
    """
    Simpler ROOT writing using awkward arrays.
    Requires: pip install awkward
    """
    try:
        import awkward as ak
        import uproot
        
        # Convert DataFrame to awkward arrays
        arrays = {}
        for col in df.columns:
            arrays[col] = ak.from_numpy(df[col].values)
        
        # Write to ROOT
        with uproot.recreate(output_path) as f:
            f[tree_name] = ak.zip(arrays)
        
        print(f"Wrote {len(df)} events to {output_path}")
        
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install with: pip install uproot awkward")