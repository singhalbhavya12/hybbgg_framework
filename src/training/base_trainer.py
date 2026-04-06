"""
Abstract base class for ML classifiers.
All trainers (BDT, DNN, etc.) must implement this interface.
"""
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from sklearn.preprocessing import StandardScaler
import pickle
import logging

logger = logging.getLogger(__name__)


class BaseTrainer(ABC):
    """Abstract base class for classifier trainers."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.metrics_history = {}

    @abstractmethod
    def train(self,
              train_data: dict,
              val_data: dict,
              **kwargs) -> dict:
        """
        Train the classifier.

        Args:
            train_data: Dict with 'X', 'y', 'w' (weights)
            val_data: Dict with 'X', 'y', 'w'
            **kwargs: Model-specific hyperparameters

        Returns:
            Metrics dictionary
        """

    @abstractmethod
    def predict(self, X: np.ndarray, scale: bool = True) -> np.ndarray:
        """
        Get prediction probabilities.

        Args:
            X: Feature array
            scale: Whether to apply standardization

        Returns:
            Prediction probabilities (shape: N,)
        """

    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance. Override in subclasses that support it."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support feature_importance")

    def save(self, filepath: str):
        """Save model, scaler, and metadata."""
        checkpoint = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'model_type': self.__class__.__name__,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(checkpoint, f)
        print(f"Model saved to {filepath}")

    def load(self, filepath: str):
        """Load model, scaler, and metadata."""
        with open(filepath, 'rb') as f:
            checkpoint = pickle.load(f)
        self.model = checkpoint['model']
        self.scaler = checkpoint['scaler']
        self.feature_columns = checkpoint['feature_columns']
        print(f"Model loaded from {filepath}")

    @staticmethod
    def from_checkpoint(filepath: str) -> 'BaseTrainer':
        """
        Load a trainer from a checkpoint file, automatically selecting the right class.

        Args:
            filepath: Path to saved checkpoint

        Returns:
            Loaded trainer instance
        """
        with open(filepath, 'rb') as f:
            checkpoint = pickle.load(f)

        model_type = checkpoint.get('model_type', 'BDTTrainer')

        # Import here to avoid circular imports
        if model_type == 'BDTTrainer':
            from src.training.bdt_trainer import BDTTrainer
            trainer = BDTTrainer()
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        trainer.model = checkpoint['model']
        trainer.scaler = checkpoint['scaler']
        trainer.feature_columns = checkpoint['feature_columns']
        return trainer
