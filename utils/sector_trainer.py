import logging
logger = logging.getLogger(__name__)
"""
Sector-Wise Model Training Module
================================

This module implements sector-level model training that:
- Combines data from all stocks within a sector
- Uses proper train/test splits to avoid data leakage
- Trains models that can generalize across stocks in the same sector
- Provides better sample size for training
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import sys
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from utils.data_loader import load_sector_data, get_data_summary
from config.sector_mapping import get_all_sectors, get_stocks_by_sector

class SectorModelTrainer:
    """
    Trains machine learning models at the sector level.
    """
    
    def __init__(self, 
                 model_dir: str = 'models/sector_models',
                 n_splits: int = 5,
                 test_size_ratio: float = 0.2):
        """
        Initialize the sector trainer.
        
        Args:
            model_dir: Directory to save trained models
            n_splits: Number of cross-validation splits
            test_size_ratio: Ratio of data to use for testing
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.n_splits = n_splits
        self.test_size_ratio = test_size_ratio
        
        self.classification_configs = {
            'LogisticRegression': {
                'class': LogisticRegression,
                'params': {
                    'random_state': 42,
                    'max_iter': 1000,
                    'class_weight': 'balanced'
                },
                'needs_scaling': True
            },
            'RandomForest': {
                'class': RandomForestClassifier,
                'params': {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'min_samples_split': 10,
                    'min_samples_leaf': 5,
                    'random_state': 42,
                    'class_weight': 'balanced',
                    'n_jobs': -1
                },
                'needs_scaling': False
            },
            'XGBoost': {
                'class': xgb.XGBClassifier,
                'params': {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'random_state': 42,
                    'eval_metric': 'logloss'
                },
                'needs_scaling': False
            }
        }

        self.regression_configs = {
            'LinearRegression': {
                'class': LinearRegression,
                'params': {},
                'needs_scaling': True
            },
            'RandomForestRegressor': {
                'class': RandomForestRegressor,
                'params': {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'min_samples_split': 10,
                    'min_samples_leaf': 5,
                    'random_state': 42,
                    'n_jobs': -1
                },
                'needs_scaling': False
            },
            'XGBRegressor': {
                'class': xgb.XGBRegressor,
                'params': {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'random_state': 42,
                    'eval_metric': 'rmse'
                },
                'needs_scaling': False
            }
        }

        self.model_configs = self.classification_configs
    
    def prepare_sector_data(self, sector: str) -> Tuple[pd.DataFrame, List[str]]:
        """
        Load and prepare data for all stocks in a sector.
        
        Args:
            sector: Sector name
            
        Returns:
            Tuple of (combined_dataframe, feature_columns)
        """
        print(f" Preparing data for {sector} sector...")
        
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
        
        print(f"   Combined {len(sector_data)} stocks into {len(combined_df)} samples")
        print(f"   Using {len(feature_columns)} features")
        
        return combined_df, feature_columns
    
    def create_train_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create train/test split ensuring no data leakage between stocks.
        
        Args:
            df: Combined sector dataframe
            
        Returns:
            Tuple of (train_df, test_df)
        """
        stocks = df['stock_symbol'].unique()
        
        n_test_stocks = max(1, int(len(stocks) * self.test_size_ratio))
        
        stocks = sorted(stocks)
        
        test_stocks = stocks[-n_test_stocks:]
        train_stocks = stocks[:-n_test_stocks]
        
        train_df = df[df['stock_symbol'].isin(train_stocks)].copy()
        test_df = df[df['stock_symbol'].isin(test_stocks)].copy()
        
        print(f"   Train stocks ({len(train_stocks)}): {', '.join(train_stocks)}")
        print(f"   Test stocks ({len(test_stocks)}): {', '.join(test_stocks)}")
        print(f"   Train samples: {len(train_df)}, Test samples: {len(test_df)}")
        
        return train_df, test_df
    
    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Train a single model.
        
        Args:
            model_name: Name of the model to train
            X_train, y_train: Training data
            X_test, y_test: Test data
            
        Returns:
            Dictionary with model results
        """
        config = self.model_configs[model_name]
        
        if model_name == 'XGBoost':
            scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
            config['params']['scale_pos_weight'] = scale_pos_weight
        
        model = config['class'](**config['params'])
        
        scaler = None
        if config['needs_scaling']:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test
        
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        confidence = np.mean(np.max(model.predict_proba(X_test_scaled), axis=1))
        
        from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
        
        precision = precision_score(y_test, y_pred, average='binary')
        recall = recall_score(y_test, y_pred, average='binary')
        f1 = f1_score(y_test, y_pred, average='binary')
        
        try:
            auc = roc_auc_score(y_test, y_pred_proba)
        except:
            auc = 0.5
        
        feature_importance = None
        if hasattr(model, 'feature_importances_'):
            feature_importance = dict(zip(X_train.columns, model.feature_importances_))
        elif hasattr(model, 'coef_'):
            feature_importance = dict(zip(X_train.columns, np.abs(model.coef_[0])))
        
        return {
            'model': model,
            'scaler': scaler,
            'accuracy': accuracy,
            'confidence': confidence,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'feature_importance': feature_importance,
            'model_type': model_name
        }

    def train_regression_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                              X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Train a regression model to predict actual returns.

        Args:
            model_name: Name of the regression model to train
            X_train, y_train: Training data
            X_test, y_test: Test data

        Returns:
            Dictionary with model results
        """
        config = self.regression_configs[model_name]

        model = config['class'](**config['params'])

        scaler = None
        if config['needs_scaling']:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test

        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        feature_importance = None
        if hasattr(model, 'feature_importances_'):
            feature_importance = dict(zip(X_train.columns, model.feature_importances_))
        elif hasattr(model, 'coef_'):
            feature_importance = dict(zip(X_train.columns, np.abs(model.coef_)))

        return {
            'model': model,
            'scaler': scaler,
            'r2_score': r2,
            'mae': mae,
            'rmse': rmse,
            'predictions': y_pred,
            'feature_importance': feature_importance,
            'model_type': model_name
        }
    
    def cross_validate_sector_comprehensive(self, sector: str) -> Dict:
        """
        Perform comprehensive cross-validation for both classification and regression.

        Args:
            sector: Sector name

        Returns:
            Dictionary with cross-validation results for both tasks
        """
        print(f"\n🤖 Comprehensive cross-validation for {sector} sector")
        logger.info("-")

        df, feature_columns = self.prepare_sector_data(sector)

        df_clean = df.dropna(subset=['target', 'target_regression']).copy()

        X = df_clean[feature_columns].fillna(0)
        y_classification = df_clean['target'].astype(int)
        y_regression = df_clean['target_regression'].astype(float)
        groups = df_clean['stock_symbol']

        print(f" Training data shape: {X.shape}")
        print(f" Classification target distribution: {y_classification.value_counts().to_dict()}")
        print(f" Regression target stats: mean={y_regression.mean():.4f}, std={y_regression.std():.4f}")

        unique_stocks = groups.unique()

        if len(unique_stocks) < self.n_splits:
            n_splits = max(2, len(unique_stocks) - 1)
        else:
            n_splits = self.n_splits

        classification_results = {model_name: [] for model_name in self.classification_configs.keys()}
        regression_results = {model_name: [] for model_name in self.regression_configs.keys()}

        for fold in range(n_splits):
            print(f"\n  Fold {fold + 1}/{n_splits}")

            stocks_list = list(unique_stocks)
            test_size = max(1, len(stocks_list) // n_splits)

            start_idx = fold * test_size
            end_idx = min(start_idx + test_size, len(stocks_list))

            test_stocks = stocks_list[start_idx:end_idx]
            train_stocks = [s for s in stocks_list if s not in test_stocks]

            train_mask = groups.isin(train_stocks)
            test_mask = groups.isin(test_stocks)

            X_train, X_test = X[train_mask], X[test_mask]
            y_class_train, y_class_test = y_classification[train_mask], y_classification[test_mask]
            y_reg_train, y_reg_test = y_regression[train_mask], y_regression[test_mask]

            print(f"    Train: {len(X_train)} samples, Test: {len(X_test)} samples")

            logger.info("     Classification Models:")
            for model_name in self.classification_configs.keys():
                try:
                    results = self.train_model(model_name, X_train, y_class_train, X_test, y_class_test)

                    fold_result = {
                        'fold': fold + 1,
                        'accuracy': results['accuracy'],
                        'confidence': results['confidence'],
                        'auc': results['auc'],
                        'precision': results['precision'],
                        'recall': results['recall'],
                        'f1_score': results['f1_score']
                    }

                    classification_results[model_name].append(fold_result)
                    print(f"      {model_name}: Acc={results['accuracy']:.3f}, AUC={results['auc']:.3f}")

                except Exception as e:
                    print(f"       {model_name} failed: {e}")

            logger.info("     Regression Models:")
            for model_name in self.regression_configs.keys():
                try:
                    results = self.train_regression_model(model_name, X_train, y_reg_train, X_test, y_reg_test)

                    fold_result = {
                        'fold': fold + 1,
                        'r2_score': results['r2_score'],
                        'mae': results['mae'],
                        'rmse': results['rmse']
                    }

                    regression_results[model_name].append(fold_result)
                    print(f"      {model_name}: R²={results['r2_score']:.3f}, MAE={results['mae']:.4f}")

                except Exception as e:
                    print(f"       {model_name} failed: {e}")

        print(f"\n COMPREHENSIVE RESULTS FOR {sector}")
        logger.info("-")

        logger.info(" CLASSIFICATION MODELS:")
        final_classification = {}
        for model_name, fold_results in classification_results.items():
            if fold_results:
                avg_metrics = {}
                for metric in ['accuracy', 'confidence', 'auc', 'precision', 'recall', 'f1_score']:
                    values = [r[metric] for r in fold_results]
                    avg_metrics[f'{metric}_mean'] = np.mean(values)
                    avg_metrics[f'{metric}_std'] = np.std(values)

                final_classification[model_name] = avg_metrics
                print(f"  {model_name}: Acc={avg_metrics['accuracy_mean']:.3f}±{avg_metrics['accuracy_std']:.3f}, "
                      f"AUC={avg_metrics['auc_mean']:.3f}±{avg_metrics['auc_std']:.3f}")

        logger.info("\n REGRESSION MODELS:")
        final_regression = {}
        for model_name, fold_results in regression_results.items():
            if fold_results:
                avg_metrics = {}
                for metric in ['r2_score', 'mae', 'rmse']:
                    values = [r[metric] for r in fold_results]
                    avg_metrics[f'{metric}_mean'] = np.mean(values)
                    avg_metrics[f'{metric}_std'] = np.std(values)

                final_regression[model_name] = avg_metrics
                print(f"  {model_name}: R²={avg_metrics['r2_score_mean']:.3f}±{avg_metrics['r2_score_std']:.3f}, "
                      f"MAE={avg_metrics['mae_mean']:.4f}±{avg_metrics['mae_std']:.4f}")

        return {
            'sector': sector,
            'classification_results': final_classification,
            'regression_results': final_regression,
            'classification_fold_details': classification_results,
            'regression_fold_details': regression_results,
            'total_samples': len(X),
            'features': len(feature_columns),
            'stocks': list(unique_stocks)
        }

    def cross_validate_sector(self, sector: str) -> Dict:
        """
        Perform cross-validation for a sector using stock-based splits.
        
        Args:
            sector: Sector name
            
        Returns:
            Dictionary with cross-validation results
        """
        print(f"\n🤖 Cross-validating models for {sector} sector")
        logger.info("-")
        
        df, feature_columns = self.prepare_sector_data(sector)
        
        df_clean = df.dropna(subset=['target']).copy()
        
        X = df_clean[feature_columns].fillna(0)
        y = df_clean['target'].astype(int)
        groups = df_clean['stock_symbol']  # For group-based splitting
        
        print(f" Training data shape: {X.shape}")
        print(f" Target distribution: {y.value_counts().to_dict()}")
        print(f"  Class balance: {y.mean():.1%} positive")
        
        unique_stocks = groups.unique()
        
        if len(unique_stocks) < self.n_splits:
            print(f"  Only {len(unique_stocks)} stocks available, reducing splits to {len(unique_stocks)-1}")
            n_splits = max(2, len(unique_stocks) - 1)
        else:
            n_splits = self.n_splits
        
        cv_results = {model_name: [] for model_name in self.model_configs.keys()}
        
        for fold in range(n_splits):
            print(f"\n  Fold {fold + 1}/{n_splits}")
            
            stocks_list = list(unique_stocks)
            test_size = max(1, len(stocks_list) // n_splits)
            
            start_idx = fold * test_size
            end_idx = min(start_idx + test_size, len(stocks_list))
            
            test_stocks = stocks_list[start_idx:end_idx]
            train_stocks = [s for s in stocks_list if s not in test_stocks]
            
            train_mask = groups.isin(train_stocks)
            test_mask = groups.isin(test_stocks)
            
            X_train, X_test = X[train_mask], X[test_mask]
            y_train, y_test = y[train_mask], y[test_mask]
            
            print(f"    Train stocks: {', '.join(train_stocks)}")
            print(f"    Test stocks: {', '.join(test_stocks)}")
            print(f"    Train: {len(X_train)} samples, Test: {len(X_test)} samples")
            
            for model_name in self.model_configs.keys():
                try:
                    results = self.train_model(model_name, X_train, y_train, X_test, y_test)
                    
                    fold_result = {
                        'fold': fold + 1,
                        'accuracy': results['accuracy'],
                        'confidence': results['confidence'],
                        'precision': results['precision'],
                        'recall': results['recall'],
                        'f1_score': results['f1_score'],
                        'auc': results['auc'],
                        'train_stocks': train_stocks,
                        'test_stocks': test_stocks
                    }
                    
                    cv_results[model_name].append(fold_result)
                    
                    print(f"    {model_name}: Acc={results['accuracy']:.3f}, "
                          f"Conf={results['confidence']:.3f}, AUC={results['auc']:.3f}")
                    
                except Exception as e:
                    print(f"     {model_name} failed: {e}")
        
        print(f"\n CROSS-VALIDATION RESULTS FOR {sector}")
        logger.info("-")
        
        final_results = {}
        for model_name, fold_results in cv_results.items():
            if fold_results:  # Only if we have results
                avg_metrics = {}
                for metric in ['accuracy', 'confidence', 'precision', 'recall', 'f1_score', 'auc']:
                    values = [r[metric] for r in fold_results]
                    avg_metrics[f'{metric}_mean'] = np.mean(values)
                    avg_metrics[f'{metric}_std'] = np.std(values)
                
                final_results[model_name] = avg_metrics
                
                print(f"{model_name}:")
                print(f"  Accuracy: {avg_metrics['accuracy_mean']:.3f} ± {avg_metrics['accuracy_std']:.3f}")
                print(f"  Confidence: {avg_metrics['confidence_mean']:.3f} ± {avg_metrics['confidence_std']:.3f}")
                print(f"  AUC: {avg_metrics['auc_mean']:.3f} ± {avg_metrics['auc_std']:.3f}")
        
        return {
            'sector': sector,
            'cv_results': final_results,
            'fold_details': cv_results,
            'total_samples': len(X),
            'features': len(feature_columns),
            'stocks': list(unique_stocks)
        }
    
    def train_final_sector_model(self, sector: str) -> Dict:
        """
        Train final models for a sector using all available data.
        
        Args:
            sector: Sector name
            
        Returns:
            Dictionary with trained models and metadata
        """
        print(f"\n Training final models for {sector} sector...")
        
        df, feature_columns = self.prepare_sector_data(sector)
        train_df, test_df = self.create_train_test_split(df)
        
        X_train = train_df[feature_columns].fillna(0)
        y_train = train_df['target'].astype(int)
        X_test = test_df[feature_columns].fillna(0)
        y_test = test_df['target'].astype(int)
        
        trained_models = {}
        
        for model_name in self.model_configs.keys():
            try:
                results = self.train_model(model_name, X_train, y_train, X_test, y_test)
                
                model_package = {
                    'model': results['model'],
                    'scaler': results['scaler'],
                    'feature_columns': feature_columns,
                    'sector': sector,
                    'model_type': model_name,
                    'test_metrics': {
                        'accuracy': results['accuracy'],
                        'confidence': results['confidence'],
                        'precision': results['precision'],
                        'recall': results['recall'],
                        'f1_score': results['f1_score'],
                        'auc': results['auc']
                    },
                    'feature_importance': results['feature_importance'],
                    'training_stocks': list(train_df['stock_symbol'].unique()),
                    'test_stocks': list(test_df['stock_symbol'].unique())
                }
                
                model_file = self.model_dir / f"{sector}_{model_name}.joblib"
                joblib.dump(model_package, model_file)
                
                trained_models[model_name] = model_package
                
                print(f"   {model_name}: Acc={results['accuracy']:.3f}, "
                      f"Conf={results['confidence']:.3f} -> {model_file}")
                
            except Exception as e:
                print(f"   {model_name} failed: {e}")
        
        return trained_models

def train_comprehensive_models() -> Dict:
    """
    Train both classification and regression models for all available sectors.

    Returns:
        Dictionary with comprehensive results for all sectors
    """
    logger.info(" TRAINING COMPREHENSIVE SECTOR MODELS")
    logger.info("=")

    summary = get_data_summary()
    available_sectors = [sector for sector, info in summary['sector_breakdown'].items()
                        if info['processed'] > 1]  # Need at least 2 stocks for sector training

    print(f" Found {len(available_sectors)} sectors with sufficient data:")
    for sector in available_sectors:
        stock_count = summary['sector_breakdown'][sector]['processed']
        print(f"   {sector}: {stock_count} stocks")

    trainer = SectorModelTrainer()
    all_results = {}

    for sector in available_sectors:
        try:
            cv_results = trainer.cross_validate_sector_comprehensive(sector)
            all_results[sector] = cv_results

            print(f" Completed comprehensive training for {sector} sector")

        except Exception as e:
            print(f" Failed to train {sector} sector: {e}")

    print(f"\n Comprehensive training complete! Results for {len(all_results)} sectors")
    logger.info("\n PERFORMANCE SUMMARY")
    logger.info("-")

    for sector, results in all_results.items():
        print(f"\n {sector.upper()} SECTOR:")

        class_results = results['classification_results']
        if class_results:
            best_class_model = max(class_results.keys(), key=lambda k: class_results[k]['accuracy_mean'])
            best_class_acc = class_results[best_class_model]['accuracy_mean']
            print(f"   Best Classification: {best_class_model} ({best_class_acc:.1%} accuracy)")

        reg_results = results['regression_results']
        if reg_results:
            best_reg_model = max(reg_results.keys(), key=lambda k: reg_results[k]['r2_score_mean'])
            best_reg_r2 = reg_results[best_reg_model]['r2_score_mean']
            print(f"   Best Regression: {best_reg_model} (R²={best_reg_r2:.3f})")

    return all_results

def train_all_sectors() -> Dict:
    """
    Train models for all available sectors.
    
    Returns:
        Dictionary with results for all sectors
    """
    logger.info(" TRAINING SECTOR-WISE MODELS")
    logger.info("=")
    
    summary = get_data_summary()
    available_sectors = [sector for sector, info in summary['sector_breakdown'].items() 
                        if info['processed'] > 0]
    
    print(f" Found {len(available_sectors)} sectors with processed data:")
    for sector in available_sectors:
        stock_count = summary['sector_breakdown'][sector]['processed']
        print(f"   {sector}: {stock_count} stocks")
    
    trainer = SectorModelTrainer()
    all_results = {}
    
    for sector in available_sectors:
        try:
            cv_results = trainer.cross_validate_sector(sector)
            
            final_models = trainer.train_final_sector_model(sector)
            
            all_results[sector] = {
                'cv_results': cv_results,
                'final_models': final_models
            }
            
            print(f" Completed {sector} sector")
            
        except Exception as e:
            print(f" Failed to train {sector} sector: {e}")
    
    print(f"\n Sector training complete! Trained models for {len(all_results)} sectors")
    
    return all_results

if __name__ == "__main__":
    logger.debug("🧪 Testing comprehensive sector training (Classification + Regression)...")

    try:
        results = train_comprehensive_models()

        print(f"\n Comprehensive training successful for {len(results)} sectors!")

        print(f"\n DETAILED RESULTS:")
        for sector, sector_results in results.items():
            print(f"\n{sector}:")

            class_results = sector_results['classification_results']
            if class_results:
                for model, metrics in class_results.items():
                    print(f"   {model}: {metrics['accuracy_mean']:.1%} acc, {metrics['auc_mean']:.3f} AUC")

            reg_results = sector_results['regression_results']
            if reg_results:
                for model, metrics in reg_results.items():
                    print(f"   {model}: R²={metrics['r2_score_mean']:.3f}, MAE={metrics['mae_mean']:.4f}")

    except Exception as e:
        print(f" Comprehensive training failed: {e}")
