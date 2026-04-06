"""
Feature engineering for HEP analysis.
Compute derived variables from base kinematics.
"""
import numpy as np
import pandas as pd
from typing import Callable, Dict


class FeatureEngineering:
    """Compute derived features from parquet data."""
    
    @staticmethod
    def invariant_mass_4vec(px: np.ndarray, 
                           py: np.ndarray, 
                           pz: np.ndarray, 
                           energy: np.ndarray) -> np.ndarray:
        """
        Compute invariant mass from 4-momentum.
        
        Args:
            px, py, pz: Momentum components (GeV)
            energy: Energy (GeV)
            
        Returns:
            Invariant mass (GeV)
        """
        p_squared = px**2 + py**2 + pz**2
        m_squared = energy**2 - p_squared
        # Protect against numerical errors
        m_squared = np.maximum(m_squared, 0)
        return np.sqrt(m_squared)
    
    @staticmethod
    def transverse_momentum(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Transverse momentum magnitude."""
        return np.sqrt(px**2 + py**2)
    
    @staticmethod
    def eta_from_pz_pt(pz: np.ndarray, pt: np.ndarray) -> np.ndarray:
        """Pseudorapidity from momentum components."""
        return np.arcsinh(pz / (pt + 1e-10))
    
    @staticmethod
    def delta_eta(eta1: np.ndarray, eta2: np.ndarray) -> np.ndarray:
        """Absolute difference in pseudorapidity."""
        return np.abs(eta1 - eta2)
    
    @staticmethod
    def delta_phi(phi1: np.ndarray, phi2: np.ndarray) -> np.ndarray:
        """Minimal angular distance in azimuthal plane."""
        delta = np.abs(phi1 - phi2)
        # Wrap to [-π, π]
        return np.minimum(delta, 2*np.pi - delta)
    
    @staticmethod
    def delta_r(eta1: np.ndarray, eta2: np.ndarray, 
                phi1: np.ndarray, phi2: np.ndarray) -> np.ndarray:
        """Angular distance in eta-phi plane."""
        d_eta = FeatureEngineering.delta_eta(eta1, eta2)
        d_phi = FeatureEngineering.delta_phi(phi1, phi2)
        return np.sqrt(d_eta**2 + d_phi**2)


class HiggsAnalysisFeatures:
    """
    Feature engineering specific to Higgs analysis.
    Expects columns from Higgs DNA output.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.fe = FeatureEngineering()
    
    def add_diphoton_features(self) -> None:
        """
        Add diphoton system features.
        
        Expects columns:
            - photon1_px, photon1_py, photon1_pz, photon1_e
            - photon2_px, photon2_py, photon2_pz, photon2_e
        """
        required = [
            'photon1_px', 'photon1_py', 'photon1_pz', 'photon1_e',
            'photon2_px', 'photon2_py', 'photon2_pz', 'photon2_e'
        ]
        
        if not all(col in self.df.columns for col in required):
            print(f"WARNING: Missing diphoton columns, skipping")
            return
        
        # Invariant mass
        px = self.df['photon1_px'] + self.df['photon2_px']
        py = self.df['photon1_py'] + self.df['photon2_py']
        pz = self.df['photon1_pz'] + self.df['photon2_pz']
        e = self.df['photon1_e'] + self.df['photon2_e']
        
        self.df['m_yy'] = self.fe.invariant_mass_4vec(px.values, py.values, pz.values, e.values)
        self.df['pt_yy'] = self.fe.transverse_momentum(px.values, py.values)
        
        # Photon kinematic variables
        self.df['pt_y1'] = self.fe.transverse_momentum(
            self.df['photon1_px'].values, self.df['photon1_py'].values
        )
        self.df['pt_y2'] = self.fe.transverse_momentum(
            self.df['photon2_px'].values, self.df['photon2_py'].values
        )
        
        if 'photon1_phi' in self.df.columns and 'photon2_phi' in self.df.columns:
            self.df['dPhi_yy'] = self.fe.delta_phi(
                self.df['photon1_phi'].values, self.df['photon2_phi'].values
            )
        
        if 'photon1_eta' in self.df.columns and 'photon2_eta' in self.df.columns:
            self.df['dEta_yy'] = self.fe.delta_eta(
                self.df['photon1_eta'].values, self.df['photon2_eta'].values
            )
            self.df['dR_yy'] = self.fe.delta_r(
                self.df['photon1_eta'].values, self.df['photon2_eta'].values,
                self.df['photon1_phi'].values, self.df['photon2_phi'].values
            )
    
    def add_dijet_features(self) -> None:
        """
        Add dijet system features.
        
        Expects columns:
            - jet1_px, jet1_py, jet1_pz, jet1_e
            - jet2_px, jet2_py, jet2_pz, jet2_e
        """
        required = [
            'jet1_px', 'jet1_py', 'jet1_pz', 'jet1_e',
            'jet2_px', 'jet2_py', 'jet2_pz', 'jet2_e'
        ]
        
        if not all(col in self.df.columns for col in required):
            print(f"WARNING: Missing dijet columns, skipping")
            return
        
        # Invariant mass
        px = self.df['jet1_px'] + self.df['jet2_px']
        py = self.df['jet1_py'] + self.df['jet2_py']
        pz = self.df['jet1_pz'] + self.df['jet2_pz']
        e = self.df['jet1_e'] + self.df['jet2_e']
        
        self.df['m_jj'] = self.fe.invariant_mass_4vec(px.values, py.values, pz.values, e.values)
        self.df['pt_jj'] = self.fe.transverse_momentum(px.values, py.values)
        
        # Jet kinematic variables
        self.df['pt_j1'] = self.fe.transverse_momentum(
            self.df['jet1_px'].values, self.df['jet1_py'].values
        )
        self.df['pt_j2'] = self.fe.transverse_momentum(
            self.df['jet2_px'].values, self.df['jet2_py'].values
        )
        
        if 'jet1_phi' in self.df.columns and 'jet2_phi' in self.df.columns:
            self.df['dPhi_jj'] = self.fe.delta_phi(
                self.df['jet1_phi'].values, self.df['jet2_phi'].values
            )
        
        if 'jet1_eta' in self.df.columns and 'jet2_eta' in self.df.columns:
            self.df['dEta_jj'] = self.fe.delta_eta(
                self.df['jet1_eta'].values, self.df['jet2_eta'].values
            )
            self.df['dR_jj'] = self.fe.delta_r(
                self.df['jet1_eta'].values, self.df['jet2_eta'].values,
                self.df['jet1_phi'].values, self.df['jet2_phi'].values
            )
    
    def add_all_features(self) -> pd.DataFrame:
        """Add all engineered features."""
        self.add_diphoton_features()
        self.add_dijet_features()
        return self.df


# Usage
if __name__ == "__main__":
    df = pd.read_parquet("data/parquet/signal_mc.parquet")
    
    feat_eng = HiggsAnalysisFeatures(df)
    df_with_features = feat_eng.add_all_features()
    
    print("New features added:")
    for col in df_with_features.columns:
        if col not in df.columns:
            print(f"  - {col}")