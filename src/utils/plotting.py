"""
Comprehensive visualization tools for HEP ML analysis.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from typing import Optional, List, Tuple

# Setup
sns.set_style('whitegrid')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'


class ClassifierVisualizer:
    """Visualization tools for classifier evaluation."""
    
    @staticmethod
    def plot_roc_curves(y_true: np.ndarray,
                       y_pred: np.ndarray,
                       sample_weight: Optional[np.ndarray] = None,
                       label: str = 'ROC Curve',
                       ax: Optional[plt.Axes] = None,
                       color: str = 'blue') -> Tuple[plt.Axes, float]:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_pred: Predicted probabilities
            sample_weight: Sample weights
            label: Curve label
            ax: Matplotlib axis
            color: Line color
            
        Returns:
            (axis, auc_score)
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred, sample_weight=sample_weight)
        roc_auc = auc(fpr, tpr)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.plot(fpr, tpr, color=color, lw=2.5, 
               label=f'{label} (AUC = {roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random Classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        return ax, roc_auc
    
    @staticmethod
    def plot_roc_comparison(results: dict,
                           sample_weight: Optional[dict] = None,
                           figsize: Tuple[int, int] = (12, 9)) -> plt.Axes:
        """
        Compare ROC curves across multiple samples.
        
        Args:
            results: Dict with keys (e.g., 'train', 'val', 'test')
                    and values (y_true, y_pred)
            sample_weight: Dict with same keys, optional weights
            figsize: Figure size
            
        Returns:
            Matplotlib axis
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (name, (y_true, y_pred)), color in zip(results.items(), colors):
            weight = sample_weight[name] if sample_weight else None
            ax, auc_score = ClassifierVisualizer.plot_roc_curves(
                y_true, y_pred, weight, label=name, ax=ax, color=color
            )
        
        plt.tight_layout()
        return ax
    
    @staticmethod
    def plot_score_distributions(y_true: np.ndarray,
                                y_pred: np.ndarray,
                                sample_weight: Optional[np.ndarray] = None,
                                bins: int = 50,
                                ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot classifier score distributions.
        
        Args:
            y_true: True labels (1=signal, 0=background)
            y_pred: Predicted scores
            sample_weight: Sample weights
            bins: Number of bins
            ax: Matplotlib axis
            
        Returns:
            Matplotlib axis
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        # Separate signal and background
        signal_mask = y_true == 1
        bkg_mask = y_true == 0
        
        signal_scores = y_pred[signal_mask]
        bkg_scores = y_pred[bkg_mask]
        
        signal_weights = sample_weight[signal_mask] if sample_weight is not None else None
        bkg_weights = sample_weight[bkg_mask] if sample_weight is not None else None
        
        # Plot histograms
        ax.hist(signal_scores, bins=bins, alpha=0.6, label='Signal', 
               weights=signal_weights, color='red', density=True)
        ax.hist(bkg_scores, bins=bins, alpha=0.6, label='Background',
               weights=bkg_weights, color='blue', density=True)
        
        ax.set_xlabel('Classifier Score', fontsize=12)
        ax.set_ylabel('Normalized Count', fontsize=12)
        ax.set_title('Classifier Score Distribution', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_yscale('log')
        
        return ax
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray,
                             y_pred: np.ndarray,
                             threshold: float = 0.5,
                             ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted probabilities
            threshold: Classification threshold
            ax: Matplotlib axis
            
        Returns:
            Matplotlib axis
        """
        y_pred_binary = (y_pred > threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred_binary)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 7))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   cbar_kws={'label': 'Count'})
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(f'Confusion Matrix (threshold={threshold})', 
                    fontsize=14, fontweight='bold')
        ax.set_xticklabels(['Background', 'Signal'])
        ax.set_yticklabels(['Background', 'Signal'], rotation=0)
        
        return ax
    
    @staticmethod
    def plot_feature_importance(feature_names: List[str],
                               importances: np.ndarray,
                               top_n: int = 20,
                               ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot feature importance.
        
        Args:
            feature_names: List of feature names
            importances: Importance scores
            top_n: Number of top features to show
            ax: Matplotlib axis
            
        Returns:
            Matplotlib axis
        """
        # Sort by importance
        indices = np.argsort(importances)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_importances, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features)
        ax.invert_yaxis()
        
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(f'Top {top_n} Feature Importances', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        return ax
    
    @staticmethod
    def plot_kinematic_comparison(df_signal: pd.DataFrame,
                                 df_bkg: pd.DataFrame,
                                 variables: List[str],
                                 sample_weight_signal: Optional[np.ndarray] = None,
                                 sample_weight_bkg: Optional[np.ndarray] = None,
                                 figsize: Tuple[int, int] = (16, 10)) -> plt.Figure:
        """
        Compare kinematic distributions between signal and background.
        
        Args:
            df_signal: Signal DataFrame
            df_bkg: Background DataFrame
            variables: List of variable names
            sample_weight_signal: Signal weights
            sample_weight_bkg: Background weights
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        n_vars = len(variables)
        n_cols = min(3, n_vars)
        n_rows = (n_vars + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_vars == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, var in enumerate(variables):
            ax = axes[idx]
            
            if var not in df_signal.columns or var not in df_bkg.columns:
                ax.text(0.5, 0.5, f'Variable {var} not found', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')
                continue
            
            # Plot
            ax.hist(df_signal[var].dropna(), bins=40, alpha=0.6, label='Signal',
                   weights=sample_weight_signal, density=True, color='red')
            ax.hist(df_bkg[var].dropna(), bins=40, alpha=0.6, label='Background',
                   weights=sample_weight_bkg, density=True, color='blue')
            
            ax.set_xlabel(var, fontsize=10)
            ax.set_ylabel('Normalized', fontsize=10)
            ax.legend(fontsize=9)
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_vars, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_training_history(train_scores: List[float],
                             val_scores: List[float],
                             metric_name: str = 'AUC',
                             ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot training and validation metric over iterations.
        
        Args:
            train_scores: Training scores per iteration
            val_scores: Validation scores per iteration
            metric_name: Name of metric
            ax: Matplotlib axis
            
        Returns:
            Matplotlib axis
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        iterations = np.arange(1, len(train_scores) + 1)
        
        ax.plot(iterations, train_scores, 'o-', label=f'Train {metric_name}',
               linewidth=2, markersize=4, color='blue')
        ax.plot(iterations, val_scores, 's-', label=f'Validation {metric_name}',
               linewidth=2, markersize=4, color='red')
        
        ax.set_xlabel('Iteration / Epoch', fontsize=12)
        ax.set_ylabel(metric_name, fontsize=12)
        ax.set_title(f'Training History - {metric_name}', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Detect overfitting
        gap = np.mean(np.array(val_scores[-5:]) - np.array(train_scores[-5:]))
        if gap > 0.05:
            ax.text(0.98, 0.05, '⚠ Overfitting detected', transform=ax.transAxes,
                   fontsize=10, color='red', fontweight='bold',
                   ha='right', va='bottom',
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        return ax
    
    @staticmethod
    def plot_threshold_metrics(y_true: np.ndarray,
                              y_pred: np.ndarray,
                              sample_weight: Optional[np.ndarray] = None,
                              ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot performance metrics vs decision threshold.
        
        Args:
            y_true: True labels
            y_pred: Predicted probabilities
            sample_weight: Sample weights
            ax: Matplotlib axis
            
        Returns:
            Matplotlib axis
        """
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        thresholds = np.linspace(0, 1, 100)
        precisions = []
        recalls = []
        f1_scores = []
        
        for threshold in thresholds:
            y_pred_binary = (y_pred > threshold).astype(int)
            
            if sample_weight is not None:
                # Weighted metrics
                precision = precision_score(y_true, y_pred_binary, 
                                           sample_weight=sample_weight,
                                           zero_division=0)
                recall = recall_score(y_true, y_pred_binary,
                                     sample_weight=sample_weight,
                                     zero_division=0)
            else:
                precision = precision_score(y_true, y_pred_binary, zero_division=0)
                recall = recall_score(y_true, y_pred_binary, zero_division=0)
            
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(thresholds, precisions, label='Precision', linewidth=2, color='blue')
        ax.plot(thresholds, recalls, label='Recall', linewidth=2, color='red')
        ax.plot(thresholds, f1_scores, label='F1-Score', linewidth=2, color='green')
        
        ax.set_xlabel('Decision Threshold', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Threshold Performance Metrics', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        
        return ax