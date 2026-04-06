"""
Train BDT classifier on MC samples.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import pickle
import logging

logger = logging.getLogger(__name__)


class BDTTrainer:
    """Train and evaluate BDT classifier."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.metrics_history = {}
    
    def train(self, 
             train_data: dict,
             val_data: dict,
             n_estimators: int = 100,
             max_depth: int = 5,
             learning_rate: float = 0.1,
             subsample: float = 0.8,
             **kwargs) -> dict:
        """
        Train BDT with weighted events.
        
        Args:
            train_data: Dict with 'X', 'y', 'w' (weights)
            val_data: Dict with 'X', 'y', 'w' for early stopping
            n_estimators: Number of boosting stages
            max_depth: Max tree depth
            learning_rate: Learning rate
            subsample: Fraction of samples for each iteration
            **kwargs: Additional arguments for GradientBoostingClassifier
            
        Returns:
            Metrics dictionary
        """
        print("\n" + "="*70)
        print("TRAINING BDT CLASSIFIER")
        print("="*70)
        
        X_train = train_data['X']
        y_train = train_data['y']
        w_train = train_data['w']
        
        # Standardize features
        print("Standardizing features...")
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        
        self.feature_columns = train_data.get('feature_columns', None)
        
        # Create and train model
        print(f"Training with parameters:")
        print(f"  n_estimators: {n_estimators}")
        print(f"  max_depth: {max_depth}")
        print(f"  learning_rate: {learning_rate}")
        print(f"  subsample: {subsample}")
        
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=self.random_state,
            verbose=1,
            **kwargs
        )
        
        self.model.fit(X_train_scaled, y_train, sample_weight=w_train)
        
        # Evaluate
        metrics = self._evaluate(train_data, val_data)
        
        print("\n" + "="*70)
        print("TRAINING RESULTS")
        print("="*70)
        for key, value in metrics.items():
            print(f"{key:.<40} {value:.6f}")
        
        return metrics
    
    def _evaluate(self, train_data: dict, val_data: dict) -> dict:
        """Evaluate on train and validation sets."""
        X_train = self.scaler.transform(train_data['X'])
        y_train = train_data['y']
        w_train = train_data['w']
        
        X_val = self.scaler.transform(val_data['X'])
        y_val = val_data['y']
        w_val = val_data['w']
        
        # Predictions
        train_pred = self.model.predict(X_train)
        train_proba = self.model.predict_proba(X_train)[:, 1]
        
        val_pred = self.model.predict(X_val)
        val_proba = self.model.predict_proba(X_val)[:, 1]
        
        # Metrics (weighted)
        metrics = {
            'train_auc': roc_auc_score(y_train, train_proba, sample_weight=w_train),
            'train_auc_unweighted': roc_auc_score(y_train, train_proba),
            'val_auc': roc_auc_score(y_val, val_proba, sample_weight=w_val),
            'val_auc_unweighted': roc_auc_score(y_val, val_proba),
        }
        
        return metrics
    
    def predict(self, X: np.ndarray, scale: bool = True) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature array
            scale: Whether to apply standardization
            
        Returns:
            Prediction probabilities (shape: N,)
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        if scale:
            X = self.scaler.transform(X)
        
        return self.model.predict_proba(X)[:, 1]
    
    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        if self.feature_columns is None:
            feature_names = [f"feature_{i}" for i in range(len(self.model.feature_importances_))]
        else:
            feature_names = self.feature_columns
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def save(self, filepath: str):
        """Save model and scaler."""
        checkpoint = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(checkpoint, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model and scaler."""
        with open(filepath, 'rb') as f:
            checkpoint = pickle.load(f)
        self.model = checkpoint['model']
        self.scaler = checkpoint['scaler']
        self.feature_columns = checkpoint['feature_columns']
        print(f"Model loaded from {filepath}")
        