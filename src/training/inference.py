"""
Apply trained classifier to data and save to ROOT files.
"""
import pandas as pd
import numpy as np
from typing import Dict, List

from src.training.bdt_trainer import BDTTrainer


class Inferencer:
    """Apply classifier to samples and prepare output."""
    
    def __init__(self, model_path: str):
        self.trainer = BDTTrainer()
        self.trainer.load(model_path)
    
    def apply_classifier(self, 
                        df: pd.DataFrame,
                        feature_columns: List[str]) -> np.ndarray:
        """
        Apply classifier to sample.
        
        Args:
            df: Input dataframe
            feature_columns: Feature columns to use
            
        Returns:
            Classifier scores
        """
        X = df[feature_columns].values
        scores = self.trainer.predict(X, scale=True)
        return scores
    
    def add_classifier_score(self,
                            df: pd.DataFrame,
                            feature_columns: List[str],
                            score_name: str = 'bdt_score') -> pd.DataFrame:
        """
        Add classifier score to dataframe.
        
        Args:
            df: Input dataframe
            feature_columns: Features for classifier
            score_name: Name of score column
            
        Returns:
            DataFrame with added score column
        """
        df = df.copy()
        df[score_name] = self.apply_classifier(df, feature_columns)
        return df