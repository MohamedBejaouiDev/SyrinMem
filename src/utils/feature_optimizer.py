import logging
logger = logging.getLogger(__name__)
"""
Feature Optimization Module
===========================

This module provides comprehensive feature selection and optimization techniques:
- Feature importance analysis (model-based)
- Correlation analysis and redundancy removal
- Permutation importance
- Recursive feature elimination
- Statistical feature selection
- Feature stability analysis across sectors
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif,
    RFE, RFECV, VarianceThreshold
)
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

import sys
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from utils.data_loader import load_sector_data, get_data_summary
from config.sector_mapping import get_all_sectors

class FeatureOptimizer:
    """
    Comprehensive feature optimization and selection.
    """
    
    def __init__(self, target_features: int = 25, correlation_threshold: float = 0.95):
        """
        Initialize the feature optimizer.
        
        Args:
            target_features: Target number of features to select
            correlation_threshold: Threshold for removing highly correlated features
        """
        self.target_features = target_features
        self.correlation_threshold = correlation_threshold
        self.feature_scores = {}
        self.selected_features = {}
    
    def analyze_feature_importance(self, X: pd.DataFrame, y: pd.Series, 
                                 task_type: str = 'classification') -> Dict[str, float]:
        """
        Analyze feature importance using multiple methods.
        
        Args:
            X: Feature matrix
            y: Target variable
            task_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with feature importance scores
        """
        importance_scores = {}
        
        if task_type == 'classification':
            rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        
        rf_model.fit(X, y)
        rf_importance = dict(zip(X.columns, rf_model.feature_importances_))
        
        if task_type == 'classification':
            xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
        else:
            xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42, eval_metric='rmse')
        
        xgb_model.fit(X, y)
        xgb_importance = dict(zip(X.columns, xgb_model.feature_importances_))
        
        if task_type == 'classification':
            # F-score
            f_scores = f_classif(X, y)[0]
            f_importance = dict(zip(X.columns, f_scores))
            
            mi_scores = mutual_info_classif(X, y, random_state=42)
            mi_importance = dict(zip(X.columns, mi_scores))
        else:
            correlations = np.abs(X.corrwith(y))
            f_importance = correlations.to_dict()
            mi_importance = f_importance.copy()
        
        for feature in X.columns:
            combined_score = (
                0.3 * rf_importance.get(feature, 0) +
                0.3 * xgb_importance.get(feature, 0) +
                0.2 * (f_importance.get(feature, 0) / max(f_importance.values()) if max(f_importance.values()) > 0 else 0) +
                0.2 * (mi_importance.get(feature, 0) / max(mi_importance.values()) if max(mi_importance.values()) > 0 else 0)
            )
            importance_scores[feature] = combined_score
        
        return importance_scores
    
    def calculate_permutation_importance(self, model, X: pd.DataFrame, y: pd.Series,
                                       scoring: str = 'accuracy') -> Dict[str, float]:
        """
        Calculate permutation importance for features.
        
        Args:
            model: Trained model
            X: Feature matrix
            y: Target variable
            scoring: Scoring metric
            
        Returns:
            Dictionary with permutation importance scores
        """
        try:
            perm_importance = permutation_importance(
                model, X, y, scoring=scoring, n_repeats=5, random_state=42, n_jobs=-1
            )
            
            return dict(zip(X.columns, perm_importance.importances_mean))
        except Exception as e:
            print(f"  Permutation importance calculation failed: {e}")
            return {col: 0 for col in X.columns}
    
    def remove_correlated_features(self, X: pd.DataFrame, 
                                 threshold: Optional[float] = None) -> List[str]:
        """
        Remove highly correlated features.
        
        Args:
            X: Feature matrix
            threshold: Correlation threshold (uses instance default if None)
            
        Returns:
            List of features to keep
        """
        if threshold is None:
            threshold = self.correlation_threshold
        
        corr_matrix = X.corr().abs()
        
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        to_drop = [column for column in upper_triangle.columns 
                  if any(upper_triangle[column] > threshold)]
        
        features_to_keep = [col for col in X.columns if col not in to_drop]
        
        print(f" Correlation analysis: Removed {len(to_drop)} highly correlated features")
        print(f"   Threshold: {threshold}, Remaining: {len(features_to_keep)} features")
        
        return features_to_keep
    
    def remove_low_variance_features(self, X: pd.DataFrame, 
                                   threshold: float = 0.01) -> List[str]:
        """
        Remove features with low variance.
        
        Args:
            X: Feature matrix
            threshold: Variance threshold
            
        Returns:
            List of features to keep
        """
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(X)
        
        selected_features = X.columns[selector.get_support()].tolist()
        removed_count = len(X.columns) - len(selected_features)
        
        print(f" Variance analysis: Removed {removed_count} low-variance features")
        print(f"   Threshold: {threshold}, Remaining: {len(selected_features)} features")
        
        return selected_features
    
    def recursive_feature_elimination(self, X: pd.DataFrame, y: pd.Series,
                                    n_features: Optional[int] = None,
                                    task_type: str = 'classification') -> List[str]:
        """
        Perform recursive feature elimination.
        
        Args:
            X: Feature matrix
            y: Target variable
            n_features: Number of features to select (uses target_features if None)
            task_type: 'classification' or 'regression'
            
        Returns:
            List of selected features
        """
        if n_features is None:
            n_features = min(self.target_features, len(X.columns))
        
        if task_type == 'classification':
            estimator = LogisticRegression(random_state=42, max_iter=1000)
        else:
            from sklearn.linear_model import LinearRegression
            estimator = LinearRegression()
        
        rfe = RFE(estimator=estimator, n_features_to_select=n_features)
        rfe.fit(X, y)
        
        selected_features = X.columns[rfe.support_].tolist()
        
        print(f" RFE analysis: Selected {len(selected_features)} features")
        
        return selected_features
    
    def optimize_features_for_sector(self, sector: str, 
                                   task_type: str = 'classification') -> Dict[str, List[str]]:
        """
        Optimize features for a specific sector.
        
        Args:
            sector: Sector name
            task_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with optimization results
        """
        print(f"\n Optimizing features for {sector} sector ({task_type})")
        logger.info("-")
        
        sector_data = load_sector_data(sector, 'processed')
        
        if not sector_data:
            raise ValueError(f"No processed data available for {sector} sector")
        
        combined_dfs = []
        for symbol, df in sector_data.items():
            df_copy = df.copy()
            df_copy['stock_symbol'] = symbol
            combined_dfs.append(df_copy)
        
        combined_df = pd.concat(combined_dfs, ignore_index=True)
        
        exclude_columns = [
            'date', 'open', 'high', 'low', 'close', 'volume', 'symbol', 'stock_symbol',
            'forward_return', 'target', 'target_strong', 'target_regression',
            'sector', 'sector_cyclical', 'sector_defensive',
            'dividends', 'stock_splits'
        ]
        
        feature_columns = [col for col in combined_df.columns 
                          if col not in exclude_columns and combined_df[col].dtype in ['float64', 'int64']]
        
        X = combined_df[feature_columns].fillna(0)
        
        if task_type == 'classification':
            y = combined_df['target'].astype(int)
        else:
            y = combined_df['target_regression'].astype(float)
        
        valid_mask = ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        print(f" Initial features: {len(feature_columns)}")
        print(f" Training samples: {len(X)}")
        
        optimization_results = {}
        
        low_var_features = self.remove_low_variance_features(X)
        X_step1 = X[low_var_features]
        optimization_results['after_variance_filter'] = low_var_features
        
        corr_features = self.remove_correlated_features(X_step1)
        X_step2 = X_step1[corr_features]
        optimization_results['after_correlation_filter'] = corr_features
        
        importance_scores = self.analyze_feature_importance(X_step2, y, task_type)
        
        sorted_features = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)
        top_importance_features = [f[0] for f in sorted_features[:self.target_features]]
        optimization_results['top_importance_features'] = top_importance_features
        
        X_top = X_step2[top_importance_features]
        rfe_features = self.recursive_feature_elimination(X_top, y, self.target_features, task_type)
        optimization_results['rfe_selected_features'] = rfe_features
        
        final_features = list(set(top_importance_features) & set(rfe_features))
        
        if len(final_features) < self.target_features * 0.7:
            final_features = top_importance_features[:self.target_features]
        
        optimization_results['final_features'] = final_features
        optimization_results['feature_importance_scores'] = importance_scores
        
        print(f"\n OPTIMIZATION SUMMARY FOR {sector}")
        logger.info("-")
        print(f"Original features: {len(feature_columns)}")
        print(f"After variance filter: {len(low_var_features)}")
        print(f"After correlation filter: {len(corr_features)}")
        print(f"Top importance features: {len(top_importance_features)}")
        print(f"RFE selected features: {len(rfe_features)}")
        print(f"Final optimized features: {len(final_features)}")
        
        print(f"\n TOP 10 FEATURES:")
        for i, (feature, score) in enumerate(sorted_features[:10]):
            print(f"  {i+1:2d}. {feature}: {score:.4f}")
        
        return optimization_results
    
    def optimize_all_sectors(self, task_types: List[str] = ['classification', 'regression']) -> Dict:
        """
        Optimize features for all available sectors.
        
        Args:
            task_types: List of task types to optimize for
            
        Returns:
            Dictionary with optimization results for all sectors
        """
        logger.info(" OPTIMIZING FEATURES FOR ALL SECTORS")
        logger.info("=")
        
        summary = get_data_summary()
        available_sectors = [sector for sector, info in summary['sector_breakdown'].items() 
                           if info['processed'] > 1]
        
        print(f" Optimizing features for {len(available_sectors)} sectors")
        print(f" Task types: {', '.join(task_types)}")
        
        all_results = {}
        
        for sector in available_sectors:
            sector_results = {}
            
            for task_type in task_types:
                try:
                    optimization_result = self.optimize_features_for_sector(sector, task_type)
                    sector_results[task_type] = optimization_result
                    
                    print(f" {sector} - {task_type}: {len(optimization_result['final_features'])} features")
                    
                except Exception as e:
                    print(f" Failed to optimize {sector} - {task_type}: {e}")
            
            if sector_results:
                all_results[sector] = sector_results
        
        self._analyze_feature_stability(all_results)
        
        return all_results
    
    def _analyze_feature_stability(self, optimization_results: Dict):
        """Analyze which features are consistently important across sectors."""
        print(f"\n FEATURE STABILITY ANALYSIS")
        logger.info("-")
        
        all_final_features = []
        for sector, sector_results in optimization_results.items():
            for task_type, task_results in sector_results.items():
                all_final_features.extend(task_results['final_features'])
        
        feature_counts = {}
        for feature in all_final_features:
            feature_counts[feature] = feature_counts.get(feature, 0) + 1
        
        sorted_features = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)
        
        total_combinations = sum(len(sector_results) for sector_results in optimization_results.values())
        
        print(f" MOST STABLE FEATURES (appearing in multiple sector/task combinations):")
        for i, (feature, count) in enumerate(sorted_features[:15]):
            stability = count / total_combinations
            print(f"  {i+1:2d}. {feature}: {count}/{total_combinations} ({stability:.1%})")
        
        self.stable_features = [f[0] for f in sorted_features if f[1] >= 2]
        
        return sorted_features
    
    def save_optimization_results(self, results: Dict, output_dir: str = 'outputs/feature_optimization'):
        """Save optimization results to files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results_file = output_path / "feature_optimization_results.joblib"
        joblib.dump(results, results_file)
        
        for sector, sector_results in results.items():
            for task_type, task_results in sector_results.items():
                feature_file = output_path / f"{sector}_{task_type}_features.txt"
                with open(feature_file, 'w') as f:
                    for feature in task_results['final_features']:
                        f.write(f"{feature}\n")
        
        if hasattr(self, 'stable_features'):
            stable_file = output_path / "stable_features.txt"
            with open(stable_file, 'w') as f:
                for feature in self.stable_features:
                    f.write(f"{feature}\n")
        
        print(f" Optimization results saved to: {output_path}")

def optimize_all_features(target_features: int = 25) -> Dict:
    """
    Convenience function to optimize features for all sectors.
    
    Args:
        target_features: Target number of features to select
        
    Returns:
        Dictionary with optimization results
    """
    optimizer = FeatureOptimizer(target_features=target_features)
    results = optimizer.optimize_all_sectors()
    optimizer.save_optimization_results(results)
    return results

if __name__ == "__main__":
    logger.debug("🧪 Testing feature optimization...")
    
    try:
        results = optimize_all_features(target_features=25)
        
        print(f"\n Feature optimization complete!")
        print(f" Optimized features for {len(results)} sectors")
        
        for sector, sector_results in results.items():
            print(f"\n {sector}:")
            for task_type, task_results in sector_results.items():
                feature_count = len(task_results['final_features'])
                print(f"   {task_type}: {feature_count} features")
        
    except Exception as e:
        print(f" Feature optimization failed: {e}")
