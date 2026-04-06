"""
Hyperparameter optimization for BDT classifier.
Includes grid search and Bayesian optimization.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import warnings

warnings.filterwarnings('ignore')

try:
    from skopt import gp_minimize, space
    from skopt.utils import use_named_args
    SKOPT_AVAILABLE = True
except ImportError:
    SKOPT_AVAILABLE = False
    print("Warning: scikit-optimize not available. Install with: pip install scikit-optimize")

import logging

logger = logging.getLogger(__name__)


class GridSearchOptimizer:
    """Grid search for BDT hyperparameters."""
    
    def __init__(self, random_state: int = 42, cv: int = 5, n_jobs: int = -1):
        """
        Args:
            random_state: Random seed
            cv: Number of cross-validation folds
            n_jobs: Number of parallel jobs (-1 = all cores)
        """
        self.random_state = random_state
        self.cv = cv
        self.n_jobs = n_jobs
        self.results = []
        self.best_params = None
        self.best_score = None
    
    def search(self,
               X: np.ndarray,
               y: np.ndarray,
               sample_weight: np.ndarray = None,
               param_grid: dict = None) -> pd.DataFrame:
        """
        Perform grid search.
        
        Args:
            X: Feature array (will be scaled)
            y: Target array
            sample_weight: Sample weights
            param_grid: Parameter grid to search
            
        Returns:
            DataFrame with results
        """
        if param_grid is None:
            param_grid = self._default_param_grid()
        
        print(f"\n{'='*70}")
        print("GRID SEARCH HYPERPARAMETER OPTIMIZATION")
        print(f"{'='*70}")
        print(f"CV Folds: {self.cv}")
        print(f"Total combinations: {self._count_combinations(param_grid)}")
        
        # Scale features once
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Generate all combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        from itertools import product
        combinations = list(product(*param_values))
        
        print(f"Evaluating {len(combinations)} combinations...\n")
        
        for idx, combo in enumerate(combinations):
            params = dict(zip(param_names, combo))
            
            # Train with cross-validation
            model = GradientBoostingClassifier(
                random_state=self.random_state,
                **params
            )
            
            if sample_weight is not None:
                # Custom CV with weights
                scores = []
                from sklearn.model_selection import StratifiedKFold
                cv = StratifiedKFold(n_splits=self.cv, shuffle=True, 
                                    random_state=self.random_state)
                
                for train_idx, val_idx in cv.split(X_scaled, y):
                    model.fit(X_scaled[train_idx], y[train_idx], 
                             sample_weight=sample_weight[train_idx])
                    y_pred = model.predict_proba(X_scaled[val_idx])[:, 1]
                    auc = roc_auc_score(y[val_idx], y_pred, 
                                       sample_weight=sample_weight[val_idx])
                    scores.append(auc)
            else:
                scores = cross_val_score(model, X_scaled, y, cv=self.cv,
                                        scoring='roc_auc', n_jobs=self.n_jobs)
            
            result = {
                'idx': idx,
                'mean_auc': np.mean(scores),
                'std_auc': np.std(scores),
                'min_auc': np.min(scores),
                'max_auc': np.max(scores),
            }
            result.update(params)
            self.results.append(result)
            
            # Print progress
            if (idx + 1) % max(1, len(combinations) // 10) == 0:
                print(f"Progress: {idx + 1}/{len(combinations)} - "
                      f"Best AUC: {max(r['mean_auc'] for r in self.results):.6f}")
        
        results_df = pd.DataFrame(self.results).sort_values('mean_auc', ascending=False)
        
        self.best_params = results_df.iloc[0].drop(['idx', 'mean_auc', 'std_auc', 
                                                     'min_auc', 'max_auc']).to_dict()
        self.best_score = results_df.iloc[0]['mean_auc']
        
        print(f"\n{'='*70}")
        print(f"Best AUC: {self.best_score:.6f}")
        print(f"Best Parameters: {self.best_params}")
        print(f"{'='*70}\n")
        
        return results_df
    
    def _count_combinations(self, param_grid: dict) -> int:
        """Count total combinations in grid."""
        count = 1
        for values in param_grid.values():
            count *= len(values)
        return count
    
    @staticmethod
    def _default_param_grid() -> dict:
        """Default parameter grid for BDT."""
        return {
            'n_estimators': [50, 100, 150, 200],
            'max_depth': [3, 4, 5, 6],
            'learning_rate': [0.01, 0.05, 0.1, 0.15],
            'subsample': [0.7, 0.8, 0.9],
        }


class BayesianOptimizer:
    """Bayesian optimization using Gaussian Process."""
    
    def __init__(self, random_state: int = 42, n_calls: int = 50, n_initial_points: int = 10):
        """
        Args:
            random_state: Random seed
            n_calls: Total number of evaluations
            n_initial_points: Random exploration points before GP kicks in
        """
        if not SKOPT_AVAILABLE:
            raise ImportError("scikit-optimize required. Install with: pip install scikit-optimize")
        
        self.random_state = random_state
        self.n_calls = n_calls
        self.n_initial_points = n_initial_points
        self.result = None
        self.best_params = None
        self.best_score = None
        self.call_count = 0
    
    def search(self,
               X: np.ndarray,
               y: np.ndarray,
               sample_weight: np.ndarray = None,
               space_config: dict = None) -> pd.DataFrame:
        """
        Perform Bayesian optimization.
        
        Args:
            X: Feature array
            y: Target array
            sample_weight: Sample weights
            space_config: Search space configuration
            
        Returns:
            DataFrame with results
        """
        if space_config is None:
            space_config = self._default_space()
        
        print(f"\n{'='*70}")
        print("BAYESIAN OPTIMIZATION")
        print(f"{'='*70}")
        print(f"Total evaluations: {self.n_calls}")
        print(f"Initial random points: {self.n_initial_points}")
        
        # Scale features once
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Define objective function
        @use_named_args(space_config)
        def objective(**params):
            """Objective function to minimize (negative AUC)."""
            self.call_count += 1
            
            model = GradientBoostingClassifier(
                random_state=self.random_state,
                **params
            )
            
            if sample_weight is not None:
                # Use weighted cross-validation
                scores = []
                from sklearn.model_selection import StratifiedKFold
                cv = StratifiedKFold(n_splits=5, shuffle=True, 
                                    random_state=self.random_state)
                
                for train_idx, val_idx in cv.split(X_scaled, y):
                    model.fit(X_scaled[train_idx], y[train_idx],
                             sample_weight=sample_weight[train_idx])
                    y_pred = model.predict_proba(X_scaled[val_idx])[:, 1]
                    auc = roc_auc_score(y[val_idx], y_pred,
                                       sample_weight=sample_weight[val_idx])
                    scores.append(auc)
            else:
                from sklearn.model_selection import cross_val_score
                scores = cross_val_score(model, X_scaled, y, cv=5, scoring='roc_auc')
            
            mean_auc = np.mean(scores)
            
            print(f"  [{self.call_count}/{self.n_calls}] AUC: {mean_auc:.6f} | "
                  f"Params: {params}")
            
            return -mean_auc  # Minimize negative AUC
        
        # Run optimization
        self.result = gp_minimize(
            objective,
            space_config,
            n_calls=self.n_calls,
            n_initial_points=self.n_initial_points,
            random_state=self.random_state,
            verbose=0,
            acq_func='EI'  # Expected Improvement
        )
        
        # Extract results
        space_names = [s.name for s in space_config]
        self.best_params = dict(zip(space_names, self.result.x))
        self.best_score = -self.result.fun
        
        print(f"\n{'='*70}")
        print(f"Best AUC: {self.best_score:.6f}")
        print(f"Best Parameters:")
        for key, value in self.best_params.items():
            print(f"  {key}: {value}")
        print(f"{'='*70}\n")
        
        return self._result_to_dataframe()
    
    def _result_to_dataframe(self) -> pd.DataFrame:
        """Convert optimization result to DataFrame."""
        space_names = [s.name for s in self.result.space.dimensions]
        
        data = []
        for i, y_val in enumerate(self.result.func_vals):
            params = dict(zip(space_names, self.result.x_iters[i]))
            params['auc'] = -y_val
            data.append(params)
        
        return pd.DataFrame(data).sort_values('auc', ascending=False).reset_index(drop=True)
    
    @staticmethod
    def _default_space() -> list:
        """Default search space for Bayesian optimization."""
        return [
            space.Integer(50, 300, name='n_estimators'),
            space.Integer(3, 10, name='max_depth'),
            space.Real(0.01, 0.2, prior='log', name='learning_rate'),
            space.Real(0.6, 1.0, name='subsample'),
        ]


class LearningCurveAnalyzer:
    """Analyze learning curves to detect overfitting."""
    
    def __init__(self, model, scaler, random_state: int = 42):
        """
        Args:
            model: Trained BDT model
            scaler: Fitted StandardScaler
            random_state: Random seed
        """
        self.model = model
        self.scaler = scaler
        self.random_state = random_state
    
    def plot_learning_curves(self,
                            X: np.ndarray,
                            y: np.ndarray,
                            sample_weight: np.ndarray = None,
                            train_sizes: list = None,
                            cv: int = 5,
                            ax=None):
        """
        Plot learning curves.
        
        Args:
            X: Feature array
            y: Target array
            sample_weight: Sample weights
            train_sizes: Training set sizes to evaluate
            cv: Number of CV folds
            ax: Matplotlib axis
        """
        from sklearn.model_selection import learning_curve
        
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        X_scaled = self.scaler.transform(X)
        
        # Compute learning curve
        train_sizes_abs, train_scores, val_scores = learning_curve(
            self.model,
            X_scaled,
            y,
            train_sizes=train_sizes,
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
        
        ax.plot(train_sizes_abs, train_mean, 'o-', color='blue', 
               label='Training AUC', linewidth=2, markersize=6)
        ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std,
                       alpha=0.2, color='blue')
        
        ax.plot(train_sizes_abs, val_mean, 's-', color='red',
               label='Validation AUC', linewidth=2, markersize=6)
        ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std,
                       alpha=0.2, color='red')
        
        ax.set_xlabel('Training Set Size', fontsize=12)
        ax.set_ylabel('AUC Score', fontsize=12)
        ax.set_title('Learning Curve', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.4, 1.05])
        
        # Detect overfitting
        gap = val_mean - train_mean
        avg_gap = np.mean(gap[-3:])
        
        if avg_gap < 0.02:
            status = "✓ Well-generalized"
            color = 'green'
        elif avg_gap < 0.05:
            status = "⚠ Slight overfitting"
            color = 'orange'
        else:
            status = "✗ Significant overfitting"
            color = 'red'
        
        ax.text(0.98, 0.05, status, transform=ax.transAxes, 
               fontsize=11, color=color, fontweight='bold',
               ha='right', va='bottom',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        return ax