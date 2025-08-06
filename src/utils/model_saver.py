import logging
logger = logging.getLogger(__name__)
"""
Model Saver Module
==================

This module handles saving and loading of trained models with all necessary metadata:
- Model serialization with joblib
- Feature scaler preservation
- Model metadata and configuration
- Performance metrics storage
- Feature importance preservation
- Model versioning and timestamps
- Production-ready model packages
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import joblib
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error, roc_auc_score

import sys
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from utils.data_loader import load_sector_data, get_data_summary
from utils.sector_trainer import SectorModelTrainer
from config.sector_mapping import get_all_sectors

class ModelPackage:
    """
    Complete model package for production deployment.
    """
    
    def __init__(self, model: Any, scaler: Any, feature_columns: List[str],
                 model_type: str, task_type: str, sector: str,
                 performance_metrics: Dict, feature_importance: Optional[Dict] = None,
                 training_config: Optional[Dict] = None):
        """
        Initialize a model package.
        
        Args:
            model: Trained model object
            scaler: Fitted feature scaler
            feature_columns: List of feature column names
            model_type: Type of model (e.g., 'LogisticRegression', 'XGBRegressor')
            task_type: 'classification' or 'regression'
            sector: Sector name
            performance_metrics: Dictionary with model performance metrics
            feature_importance: Dictionary with feature importance scores
            training_config: Training configuration used
        """
        self.model = model
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.model_type = model_type
        self.task_type = task_type
        self.sector = sector
        self.performance_metrics = performance_metrics
        self.feature_importance = feature_importance or {}
        self.training_config = training_config or {}
        
        # Metadata
        self.created_at = datetime.now().isoformat()
        self.version = "1.0"
        self.package_id = f"{sector}_{task_type}_{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def predict(self, X: pd.DataFrame) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Make predictions with the packaged model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions (and probabilities for classification)
        """
        if not all(col in X.columns for col in self.feature_columns):
            missing_features = [col for col in self.feature_columns if col not in X.columns]
            raise ValueError(f"Missing features: {missing_features}")
        
        X_features = X[self.feature_columns]
        
        X_scaled = self.scaler.transform(X_features)
        
        predictions = self.model.predict(X_scaled)
        
        if self.task_type == 'classification' and hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_scaled)
            return predictions, probabilities[:, 1]  # Return positive class probabilities
        
        return predictions
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores."""
        if self.feature_importance:
            return self.feature_importance
        
        if hasattr(self.model, 'feature_importances_'):
            return dict(zip(self.feature_columns, self.model.feature_importances_))
        elif hasattr(self.model, 'coef_'):
            coef = np.abs(self.model.coef_).flatten()
            return dict(zip(self.feature_columns, coef))
        
        return {}
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get complete model metadata."""
        return {
            'package_id': self.package_id,
            'model_type': self.model_type,
            'task_type': self.task_type,
            'sector': self.sector,
            'created_at': self.created_at,
            'version': self.version,
            'feature_count': len(self.feature_columns),
            'feature_columns': self.feature_columns,
            'performance_metrics': self.performance_metrics,
            'training_config': self.training_config,
            'scaler_type': type(self.scaler).__name__
        }

class ModelSaver:
    """
    Handles saving and loading of model packages.
    """
    
    def __init__(self, models_dir: str = 'models/production'):
        """
        Initialize the model saver.
        
        Args:
            models_dir: Directory to save models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
    def train_and_save_sector_models(self, sector: str, 
                                   use_optimized_features: bool = True,
                                   save_individual_models: bool = True) -> Dict[str, ModelPackage]:
        """
        Train and save all models for a specific sector.
        
        Args:
            sector: Sector name
            use_optimized_features: Whether to use optimized feature set
            save_individual_models: Whether to save individual model files
            
        Returns:
            Dictionary of trained model packages
        """
        print(f"\n🤖 Training and saving models for {sector} sector")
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
        
        all_feature_columns = [col for col in combined_df.columns 
                              if col not in exclude_columns and combined_df[col].dtype in ['float64', 'int64']]
        
        if use_optimized_features:
            optimized_features_file = Path('outputs/feature_optimization') / f"{sector}_classification_features.txt"
            if optimized_features_file.exists():
                with open(optimized_features_file, 'r') as f:
                    feature_columns = [line.strip() for line in f.readlines()]
                print(f" Using {len(feature_columns)} optimized features")
            else:
                feature_columns = all_feature_columns[:25]  # Use top 25 if no optimization file
                print(f" Using top {len(feature_columns)} features (no optimization file found)")
        else:
            feature_columns = all_feature_columns
            print(f" Using all {len(feature_columns)} features")
        
        X = combined_df[feature_columns].fillna(0)
        y_classification = combined_df['target'].astype(int)
        y_regression = combined_df['target_regression'].astype(float)
        
        valid_class_mask = ~y_classification.isna()
        valid_reg_mask = ~y_regression.isna()
        
        print(f" Training samples - Classification: {valid_class_mask.sum()}, Regression: {valid_reg_mask.sum()}")
        
        from sklearn.linear_model import LogisticRegression, LinearRegression
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        import xgboost as xgb

        model_configs = {
            'classification': {
                'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
                'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
            },
            'regression': {
                'LinearRegression': LinearRegression(),
                'RandomForestRegressor': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
                'XGBRegressor': xgb.XGBRegressor(n_estimators=100, random_state=42, eval_metric='rmse')
            }
        }
        
        trained_packages = {}
        
        print(f"\n Training classification models...")
        X_class = X[valid_class_mask]
        y_class = y_classification[valid_class_mask]
        
        scaler_class = RobustScaler()
        X_class_scaled = scaler_class.fit_transform(X_class)
        
        for model_name, model in model_configs['classification'].items():
            try:
                print(f"   Training {model_name}...")

                model.fit(X_class_scaled, y_class)
                
                y_pred = model.predict(X_class_scaled)
                accuracy = accuracy_score(y_class, y_pred)
                
                performance_metrics = {'accuracy': accuracy}
                
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X_class_scaled)[:, 1]
                    auc = roc_auc_score(y_class, y_proba)
                    performance_metrics['auc'] = auc
                
                feature_importance = {}
                if hasattr(model, 'feature_importances_'):
                    feature_importance = dict(zip(feature_columns, model.feature_importances_))
                elif hasattr(model, 'coef_'):
                    coef = np.abs(model.coef_).flatten()
                    feature_importance = dict(zip(feature_columns, coef))
                
                package = ModelPackage(
                    model=model,
                    scaler=scaler_class,
                    feature_columns=feature_columns,
                    model_type=model_name,
                    task_type='classification',
                    sector=sector,
                    performance_metrics=performance_metrics,
                    feature_importance=feature_importance,
                    training_config={'model_type': model_name}
                )
                
                trained_packages[f"{model_name}_classification"] = package
                
                if save_individual_models:
                    model_file = self.models_dir / f"{sector}_{model_name}_classification.joblib"
                    joblib.dump(package, model_file)
                    print(f"       Saved to {model_file}")
                
                print(f"       {model_name}: Accuracy={accuracy:.3f}")
                
            except Exception as e:
                print(f"       Failed to train {model_name}: {e}")
        
        print(f"\n Training regression models...")
        X_reg = X[valid_reg_mask]
        y_reg = y_regression[valid_reg_mask]
        
        scaler_reg = RobustScaler()
        X_reg_scaled = scaler_reg.fit_transform(X_reg)
        
        for model_name, model in model_configs['regression'].items():
            try:
                print(f"   Training {model_name}...")

                model.fit(X_reg_scaled, y_reg)
                
                y_pred = model.predict(X_reg_scaled)
                r2 = r2_score(y_reg, y_pred)
                mae = mean_absolute_error(y_reg, y_pred)
                
                performance_metrics = {
                    'r2_score': r2,
                    'mae': mae
                }
                
                feature_importance = {}
                if hasattr(model, 'feature_importances_'):
                    feature_importance = dict(zip(feature_columns, model.feature_importances_))
                elif hasattr(model, 'coef_'):
                    coef = np.abs(model.coef_).flatten()
                    feature_importance = dict(zip(feature_columns, coef))
                
                package = ModelPackage(
                    model=model,
                    scaler=scaler_reg,
                    feature_columns=feature_columns,
                    model_type=model_name,
                    task_type='regression',
                    sector=sector,
                    performance_metrics=performance_metrics,
                    feature_importance=feature_importance,
                    training_config={'model_type': model_name}
                )
                
                trained_packages[f"{model_name}_regression"] = package
                
                if save_individual_models:
                    model_file = self.models_dir / f"{sector}_{model_name}_regression.joblib"
                    joblib.dump(package, model_file)
                    print(f"       Saved to {model_file}")
                
                print(f"       {model_name}: R²={r2:.3f}, MAE={mae:.4f}")
                
            except Exception as e:
                print(f"       Failed to train {model_name}: {e}")
        
        self._save_sector_summary(sector, trained_packages)
        
        print(f"\n Completed training and saving for {sector} sector")
        print(f" Saved {len(trained_packages)} model packages")
        
        return trained_packages
    
    def _save_sector_summary(self, sector: str, packages: Dict[str, ModelPackage]):
        """Save a summary of all models for a sector."""
        summary = {
            'sector': sector,
            'created_at': datetime.now().isoformat(),
            'total_models': len(packages),
            'models': {}
        }
        
        for package_name, package in packages.items():
            summary['models'][package_name] = {
                'model_type': package.model_type,
                'task_type': package.task_type,
                'performance_metrics': package.performance_metrics,
                'feature_count': len(package.feature_columns),
                'package_id': package.package_id
            }
        
        summary_file = self.models_dir / f"{sector}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f" Sector summary saved to {summary_file}")
    
    def save_all_sector_models(self) -> Dict[str, Dict[str, ModelPackage]]:
        """
        Train and save models for all available sectors.
        
        Returns:
            Dictionary with all trained model packages
        """
        logger.info(" TRAINING AND SAVING ALL SECTOR MODELS")
        logger.info("=")
        
        summary = get_data_summary()
        available_sectors = [sector for sector, info in summary['sector_breakdown'].items() 
                           if info['processed'] > 1]
        
        print(f" Training models for {len(available_sectors)} sectors: {', '.join(available_sectors)}")
        
        all_packages = {}
        
        for sector in available_sectors:
            try:
                sector_packages = self.train_and_save_sector_models(sector)
                all_packages[sector] = sector_packages
                
            except Exception as e:
                print(f" Failed to train models for {sector}: {e}")
        
        self._save_global_summary(all_packages)
        
        print(f"\n Model training and saving complete!")
        print(f" Saved models for {len(all_packages)} sectors")
        
        return all_packages
    
    def _save_global_summary(self, all_packages: Dict[str, Dict[str, ModelPackage]]):
        """Save a global summary of all trained models."""
        global_summary = {
            'created_at': datetime.now().isoformat(),
            'total_sectors': len(all_packages),
            'total_models': sum(len(packages) for packages in all_packages.values()),
            'sectors': {}
        }
        
        for sector, packages in all_packages.items():
            sector_info = {
                'model_count': len(packages),
                'classification_models': len([p for p in packages.values() if p.task_type == 'classification']),
                'regression_models': len([p for p in packages.values() if p.task_type == 'regression']),
                'best_classification': None,
                'best_regression': None
            }
            
            class_models = {name: pkg for name, pkg in packages.items() if pkg.task_type == 'classification'}
            reg_models = {name: pkg for name, pkg in packages.items() if pkg.task_type == 'regression'}
            
            if class_models:
                best_class = max(class_models.items(), key=lambda x: x[1].performance_metrics.get('accuracy', 0))
                sector_info['best_classification'] = {
                    'model': best_class[0],
                    'accuracy': best_class[1].performance_metrics.get('accuracy', 0)
                }
            
            if reg_models:
                best_reg = max(reg_models.items(), key=lambda x: x[1].performance_metrics.get('r2_score', -1))
                sector_info['best_regression'] = {
                    'model': best_reg[0],
                    'r2_score': best_reg[1].performance_metrics.get('r2_score', 0)
                }
            
            global_summary['sectors'][sector] = sector_info
        
        summary_file = self.models_dir / "global_model_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(global_summary, f, indent=2)
        
        print(f" Global summary saved to {summary_file}")
    
    def load_model_package(self, model_file: str) -> ModelPackage:
        """Load a saved model package."""
        return joblib.load(model_file)
    
    def list_available_models(self) -> Dict[str, List[str]]:
        """List all available saved models by sector."""
        models_by_sector = {}
        
        for model_file in self.models_dir.glob("*.joblib"):
            if "_summary" not in model_file.stem:
                parts = model_file.stem.split('_')
                if len(parts) >= 3:
                    sector = parts[0]
                    model_name = '_'.join(parts[1:-1])
                    task_type = parts[-1]
                    
                    if sector not in models_by_sector:
                        models_by_sector[sector] = []
                    
                    models_by_sector[sector].append(f"{model_name}_{task_type}")
        
        return models_by_sector

def save_all_production_models() -> Dict:
    """
    Convenience function to train and save all production models.
    
    Returns:
        Dictionary with all trained model packages
    """
    saver = ModelSaver()
    return saver.save_all_sector_models()

if __name__ == "__main__":
    logger.debug("🧪 Testing model saving...")
    
    try:
        all_packages = save_all_production_models()
        
        print(f"\n Model saving complete!")
        
        for sector, packages in all_packages.items():
            print(f"\n {sector}:")
            for package_name, package in packages.items():
                metrics = package.performance_metrics
                if package.task_type == 'classification':
                    print(f"    {package_name}: Accuracy={metrics.get('accuracy', 0):.3f}")
                else:
                    print(f"    {package_name}: R²={metrics.get('r2_score', 0):.3f}")
        
        saver = ModelSaver()
        available_models = saver.list_available_models()
        print(f"\n Available models: {available_models}")
        
    except Exception as e:
        print(f" Model saving failed: {e}")
