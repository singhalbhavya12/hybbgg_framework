"""
Validation curves and overfitting detection.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import validation_curve
from sklearn.metrics import roc_auc_score
from typing import Optional, Tuple, List

import logging
logger = logging.getLogger(__name__)


class ValidationCurveAnalyzer:
    """Analyze how hyperparameters affect generalization."""
    
    def __init__(self, base_model, scaler, random_state: int = 42):
        """
        Args:
            base_model: Base BDT model
            scaler: Fitted StandardScaler
            random_state: Random seed
        """
        self.base_model = base_model
        self.scaler = scaler
        self.random_state = random_state
    
    def plot_validation_curve(self,
                             X: np.ndarray,
                             y: np.ndarray,
                             param_name: str,
                             param_range: list,
                             sample_weight: Optional[np.ndarray] = None,
                             cv: int = 5,
                             ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot validation curve for a single parameter.
        
        Args:
            X: Feature array
            y: Target array
            param_name: Name of parameter to vary
            param_range: Range of parameter values
            sample_weight: Sample weights
            cv: Number of CV folds
            ax: Matplotlib axis
            
        Returns:
            Matplotlib axis
        """
        X_scaled = self.scaler.transform(X)
        
        print(f"\nAnalyzing validation curve for '{param_name}'...")
        print(f"Parameter range: {param_range}")
        
        # Compute validation curve
        train_scores, val_scores = validation_curve(
            self.base_model,
            X_scaled,
            y,
            param_name=param_name,
            param_range=param_range,
            cv=cv,
            scoring='roc_auc',
            fit_params={'sample_weight': sample_weight} if sample_weight is not None else None,
            n_jobs=-1,
            verbose=1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        # Convert param_range to string for plotting if necessary
        x_range = range(len(param_range))
        
        ax.plot(x_range, train_mean, 'o-', color='blue', label='Training AUC',
               linewidth=2, markersize=8)
        ax.fill_between(x_range, train_mean - train_std, train_mean + train_std,
                       alpha=0.2, color='blue')
        
        ax.plot(x_range, val_mean, 's-', color='red', label='Validation AUC',
               linewidth=2, markersize=8)
        ax.fill_between(x_range, val_mean - val_std, val_mean + val_std,
                       alpha=0.2, color='red')
        
        ax.set_xticks(x_range)
        ax.set_xticklabels([str(p) for p in param_range])
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel('AUC Score', fontsize=12)
        ax.set_title(f'Validation Curve: {param_name}', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.4, 1.05])
        
        # Determine optimal parameter
        best_idx = np.argmax(val_mean)
        best_param = param_range[best_idx]
        best_val_score = val_mean[best_idx]
        
        ax.axvline(x=best_idx, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
        ax.text(best_idx, 0.42, f'Optimal: {best_param}\nAUC: {best_val_score:.4f}',
               ha='center', fontsize=10, 
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        print(f"Best {param_name}: {best_param} (AUC: {best_val_score:.6f})")
        
        return ax


class OverfittingDetector:
    """Detect and quantify overfitting."""
    
    @staticmethod
    def analyze_generalization_gap(train_scores: np.ndarray,
                                   val_scores: np.ndarray,
                                   window_size: int = 5) -> dict:
        """
        Analyze generalization gap.
        
        Args:
            train_scores: Training scores (e.g., AUC per epoch)
            val_scores: Validation scores
            window_size: Window for moving average
            
        Returns:
            Dict with overfitting metrics
        """
        # Compute gap
        gap = val_scores - train_scores
        
        # Moving average
        moving_gap = pd.Series(gap).rolling(window_size, min_periods=1).mean().values
        
        # Metrics
        avg_gap = np.mean(gap[-window_size:])
        max_gap = np.max(gap)
        increasing_gap = np.mean(gap[-window_size:]) > np.mean(gap[:window_size])
        
        # Final scores
        final_train = train_scores[-1]
        final_val = val_scores[-1]
        final_gap = final_val - final_train
        
        return {
            'avg_gap': avg_gap,
            'max_gap': max_gap,
            'final_gap': final_gap,
            'is_increasing': increasing_gap,
            'final_train_score': final_train,
            'final_val_score': final_val,
            'gap_trend': 'Increasing' if increasing_gap else 'Stable/Decreasing',
            'overfitting_level': 'Severe' if avg_gap > 0.1 else 
                                'Moderate' if avg_gap > 0.05 else
                                'Slight' if avg_gap > 0.02 else 'None'
        }
    
    @staticmethod
    def plot_overfitting_diagnostics(train_scores: np.ndarray,
                                    val_scores: np.ndarray,
                                    train_losses: Optional[np.ndarray] = None,
                                    val_losses: Optional[np.ndarray] = None,
                                    figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
        """
        Comprehensive overfitting diagnostics.
        
        Args:
            train_scores: Training metric scores
            val_scores: Validation metric scores
            train_losses: Training losses (optional)
            val_losses: Validation losses (optional)
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        iterations = np.arange(1, len(train_scores) + 1)
        
        # Plot 1: Scores
        ax = axes[0, 0]
        ax.plot(iterations, train_scores, 'o-', label='Train', color='blue', linewidth=2)
        ax.plot(iterations, val_scores, 's-', label='Validation', color='red', linewidth=2)
        ax.fill_between(iterations, train_scores, val_scores, 
                       where=(val_scores >= train_scores), alpha=0.2, color='green',
                       label='Good generalization')
        ax.fill_between(iterations, train_scores, val_scores,
                       where=(val_scores < train_scores), alpha=0.2, color='red',
                       label='Overfitting region')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('AUC Score')
        ax.set_title('Training vs Validation Scores')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Generalization gap
        ax = axes[0, 1]
        gap = val_scores - train_scores
        ax.plot(iterations, gap, 'o-', color='purple', linewidth=2)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.axhline(y=0.02, color='green', linestyle='--', alpha=0.5, label='Good (gap < 0.02)')
        ax.axhline(y=0.05, color='orange', linestyle='--', alpha=0.5, label='Moderate (gap < 0.05)')
        ax.axhline(y=0.1, color='red', linestyle='--', alpha=0.5, label='Severe (gap > 0.1)')
        ax.fill_between(iterations, 0, gap, where=(gap > 0), alpha=0.1, color='red')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Validation - Training AUC')
        ax.set_title('Generalization Gap')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Losses (if provided)
        if train_losses is not None and val_losses is not None:
            ax = axes[1, 0]
            ax.plot(iterations, train_losses, 'o-', label='Train', color='blue', linewidth=2)
            ax.plot(iterations, val_losses, 's-', label='Validation', color='red', linewidth=2)
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Loss')
            ax.set_title('Training vs Validation Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
        else:
            axes[1, 0].text(0.5, 0.5, 'Loss data not provided', 
                          ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].axis('off')
        
        # Plot 4: Diagnostics summary
        ax = axes[1, 1]
        diagnostics = OverfittingDetector.analyze_generalization_gap(train_scores, val_scores)
        
        ax.axis('off')
        summary_text = f"""
OVERFITTING DIAGNOSTICS SUMMARY

Final Training Score:  {diagnostics['final_train_score']:.6f}
Final Validation Score: {diagnostics['final_val_score']:.6f}
Final Gap: {diagnostics['final_gap']:.6f}

Average Gap (last 5): {diagnostics['avg_gap']:.6f}
Maximum Gap: {diagnostics['max_gap']:.6f}
Gap Trend: {diagnostics['gap_trend']}

DIAGNOSIS: {diagnostics['overfitting_level']} overfitting

{'✓ Model generalizes well' if diagnostics['overfitting_level'] == 'None' else
 '⚠ Monitor for overfitting' if diagnostics['overfitting_level'] in ['Slight', 'Moderate'] else
 '✗ Model overfitting detected'}
        """
        
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def early_stopping_criterion(val_scores: np.ndarray,
                                patience: int = 10,
                                min_delta: float = 1e-4) -> Tuple[bool, int]:
        """
        Determine if early stopping should trigger.
        
        Args:
            val_scores: Validation scores across iterations
            patience: Number of iterations without improvement
            min_delta: Minimum improvement threshold
            
        Returns:
            (should_stop, best_iteration)
        """
        best_score = val_scores[0]
        best_iter = 0
        
        for i, score in enumerate(val_scores):
            if score > best_score + min_delta:
                best_score = score
                best_iter = i
        
        iterations_no_improve = len(val_scores) - 1 - best_iter
        should_stop = iterations_no_improve >= patience
        
        return should_stop, best_iter