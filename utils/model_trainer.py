import logging
logger = logging.getLogger(__name__)
"""
Model Training Module
====================

This module handles training machine learning models for stock prediction.
It implements proper time series cross-validation and tracks multiple metrics.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score, precision_score, recall_score, f1_score
import xgboost as xgb
import time

def load_processed_data(symbol: str, data_dir: str = 'data/processed') -> tuple:
    """
    Load processed feature data for a stock.
    
    Args:
        symbol: Stock symbol
        data_dir: Directory containing processed data
        
    Returns:
        Tuple of (features_df, feature_columns, target)
    """
    feature_file = Path(data_dir) / f"{symbol}_features.csv"
    feature_list_file = Path(data_dir) / f"{symbol}_feature_list.txt"
    
    if not feature_file.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_file}")
    
    df = pd.read_csv(feature_file)
    
    if feature_list_file.exists():
        with open(feature_list_file, 'r') as f:
            feature_columns = [line.strip() for line in f.readlines()]
    else:
        exclude_columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'symbol',
                          'forward_return', 'target', 'target_strong', 'target_regression']
        feature_columns = [col for col in df.columns if col not in exclude_columns]
    
    feature_columns = [col for col in feature_columns if col in df.columns]
    
    return df, feature_columns, 'target'

def prepare_data_for_training(df: pd.DataFrame, feature_columns: list, target_column: str) -> tuple:
    """
    Prepare data for model training.
    
    Args:
        df: Input DataFrame
        feature_columns: List of feature column names
        target_column: Target column name
        
    Returns:
        Tuple of (X, y, dates)
    """
    df_clean = df.dropna(subset=[target_column]).copy()
    
    X = df_clean[feature_columns].fillna(0)
    y = df_clean[target_column].astype(int)
    dates = pd.to_datetime(df_clean['date']) if 'date' in df_clean.columns else None
    
    print(f" Training data shape: {X.shape}")
    print(f" Target distribution: {y.value_counts().to_dict()}")
    print(f"  Class balance: {y.mean():.1%} positive")
    
    return X, y, dates

def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series, 
                             X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Train and evaluate Logistic Regression model."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    confidence = np.mean(np.max(model.predict_proba(X_test_scaled), axis=1))
    
    return {
        'model': model,
        'scaler': scaler,
        'accuracy': accuracy,
        'confidence': confidence,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'model_type': 'LogisticRegression'
    }

def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series,
                       X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Train and evaluate Random Forest model."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    confidence = np.mean(np.max(model.predict_proba(X_test), axis=1))
    
    return {
        'model': model,
        'scaler': None,
        'accuracy': accuracy,
        'confidence': confidence,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'model_type': 'RandomForest',
        'feature_importance': dict(zip(X_train.columns, model.feature_importances_))
    }

def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series,
                 X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Train and evaluate XGBoost model."""
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    confidence = np.mean(np.max(model.predict_proba(X_test), axis=1))
    
    return {
        'model': model,
        'scaler': None,
        'accuracy': accuracy,
        'confidence': confidence,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'model_type': 'XGBoost',
        'feature_importance': dict(zip(X_train.columns, model.feature_importances_))
    }

def evaluate_model_performance(results: dict, y_test: pd.Series, model_name: str) -> dict:
    """Evaluate model performance and return detailed metrics."""
    y_pred = results['predictions']
    y_pred_proba = results['probabilities']
    
    accuracy = results['accuracy']
    confidence = results['confidence']
    
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
    
    precision = precision_score(y_test, y_pred, average='binary')
    recall = recall_score(y_test, y_pred, average='binary')
    f1 = f1_score(y_test, y_pred, average='binary')
    
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'confidence': confidence,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc': auc,
        'true_positives': int(tp),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'total_samples': len(y_test)
    }

def train_neural_network(X_train, y_train, X_test, y_test):
    """Train Neural Network (MLPClassifier) model."""
    start_time = time.time()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(100, 50),
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)

    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)

    return {
        'model': model,
        'scaler': scaler,
        'predictions': y_pred,
        'probabilities': y_proba[:, 1],
        'accuracy': accuracy,
        'training_time': training_time,
        'feature_importance': None
    }

def train_svm(X_train, y_train, X_test, y_test):
    """Train Support Vector Machine model."""
    start_time = time.time()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = SVC(
        kernel='rbf',
        probability=True,
        random_state=42,
        C=1.0
    )

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)

    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)

    return {
        'model': model,
        'scaler': scaler,
        'predictions': y_pred,
        'probabilities': y_proba[:, 1],
        'accuracy': accuracy,
        'training_time': training_time,
        'feature_importance': None
    }

def train_gradient_boosting(X_train, y_train, X_test, y_test):
    """Train Gradient Boosting Classifier."""
    start_time = time.time()

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)
    feature_importance = model.feature_importances_

    return {
        'model': model,
        'scaler': None,
        'predictions': y_pred,
        'probabilities': y_proba[:, 1],
        'accuracy': accuracy,
        'training_time': training_time,
        'feature_importance': feature_importance
    }

def train_adaboost(X_train, y_train, X_test, y_test):
    """Train AdaBoost Classifier."""
    start_time = time.time()

    model = AdaBoostClassifier(
        n_estimators=100,
        learning_rate=1.0,
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)
    feature_importance = model.feature_importances_

    return {
        'model': model,
        'scaler': None,
        'predictions': y_pred,
        'probabilities': y_proba[:, 1],
        'accuracy': accuracy,
        'training_time': training_time,
        'feature_importance': feature_importance
    }

def train_decision_tree(X_train, y_train, X_test, y_test):
    """Train Decision Tree Classifier."""
    start_time = time.time()

    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)
    feature_importance = model.feature_importances_

    return {
        'model': model,
        'scaler': None,
        'predictions': y_pred,
        'probabilities': y_proba[:, 1],
        'accuracy': accuracy,
        'training_time': training_time,
        'feature_importance': feature_importance
    }

def train_naive_bayes(X_train, y_train, X_test, y_test):
    """Train Naive Bayes Classifier."""
    start_time = time.time()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = GaussianNB()

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)

    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)

    return {
        'model': model,
        'scaler': scaler,
        'predictions': y_pred,
        'probabilities': y_proba[:, 1],
        'accuracy': accuracy,
        'training_time': training_time,
        'feature_importance': None
    }

def train_knn(X_train, y_train, X_test, y_test):
    """Train K-Nearest Neighbors Classifier."""
    start_time = time.time()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(
        n_neighbors=5,
        weights='distance'
    )

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)

    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)

    return {
        'model': model,
        'scaler': scaler,
        'predictions': y_pred,
        'probabilities': y_proba[:, 1],
        'accuracy': accuracy,
        'training_time': training_time,
        'feature_importance': None
    }

def train_models_comprehensive(symbol: str,
                data_dir: str = 'data/processed',
                model_dir: str = 'models',
                n_splits: int = 5) -> dict:
    """
    Train ALL models for comprehensive comparison and validation.

    This function trains 10 different ML models on the same dataset:
    - LogisticRegression, RandomForest, XGBoost (existing)
    - Neural Network, SVM, Gradient Boosting, AdaBoost (new)
    - Decision Tree, Naive Bayes, KNN (new)

    Args:
        symbol: Stock symbol
        data_dir: Directory containing processed data
        model_dir: Directory to save trained models
        n_splits: Number of time series splits for cross-validation

    Returns:
        Dictionary with comprehensive training results for all models
    """
    print(f"\n🤖 COMPREHENSIVE MODEL TRAINING for {symbol}")
    print("=" * 60)
    print("Training 10 different ML models for comprehensive comparison:")
    print("• LogisticRegression, RandomForest, XGBoost")
    print("• Neural Network, SVM, Gradient Boosting")
    print("• AdaBoost, Decision Tree, Naive Bayes, KNN")
    logger.info("-")

    try:
        logger.info(" Loading processed data...")
        X, y, feature_columns = load_processed_data(symbol, data_dir)

        print(f" Training data shape: {X.shape}")
        print(f" Target distribution: {dict(y.value_counts())}")
        print(f"  Class balance: {(y.sum() / len(y) * 100):.1f}% positive")

        # Define ALL models to train
        model_functions = {
            'LogisticRegression': train_logistic_regression,
            'RandomForest': train_random_forest,
            'XGBoost': train_xgboost,
            'NeuralNetwork': train_neural_network,
            'SVM': train_svm,
            'GradientBoosting': train_gradient_boosting,
            'AdaBoost': train_adaboost,
            'DecisionTree': train_decision_tree,
            'NaiveBayes': train_naive_bayes,
            'KNN': train_knn
        }

        print(f" Performing {n_splits}-fold time series cross-validation...")
        print(f" Training {len(model_functions)} models...")

        # Initialize results storage
        all_results = {model_name: [] for model_name in model_functions.keys()}
        training_times = {model_name: [] for model_name in model_functions.keys()}

        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=n_splits)

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            print(f"\n  Fold {fold + 1}/{n_splits}")

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            print(f"    Train: {len(X_train)} samples, Test: {len(X_test)} samples")

            # Train all models for this fold
            for model_name, train_func in model_functions.items():
                try:
                    model_results = train_func(X_train, y_train, X_test, y_test)
                    metrics = evaluate_model_performance(model_results, y_test, model_name)
                    metrics['fold'] = fold + 1
                    metrics['training_time'] = model_results.get('training_time', 0)

                    all_results[model_name].append(metrics)
                    training_times[model_name].append(model_results.get('training_time', 0))

                except Exception as e:
                    print(f"    {model_name}: FAILED - {e}")
                    # Add failed result
                    failed_metrics = {
                        'accuracy': 0, 'confidence': 0, 'auc': 0, 'precision': 0,
                        'recall': 0, 'f1_score': 0, 'fold': fold + 1, 'training_time': 0
                    }
                    all_results[model_name].append(failed_metrics)
                    training_times[model_name].append(0)

            # Print fold results
            print("    Results:")
            for model_name in model_functions.keys():
                if all_results[model_name] and len(all_results[model_name]) > fold:
                    metrics = all_results[model_name][fold]
                    print(f"      {model_name}: Acc={metrics['accuracy']:.3f}, "
                          f"AUC={metrics['auc']:.3f}, Time={metrics['training_time']:.2f}s")

        print(f"\n COMPREHENSIVE CROSS-VALIDATION RESULTS FOR {symbol}")
        print("=" * 60)

        # Calculate final results for all models
        final_results = {}
        for model_name in model_functions.keys():
            if all_results[model_name]:
                metrics_df = pd.DataFrame(all_results[model_name])

                avg_metrics = {
                    'accuracy_mean': metrics_df['accuracy'].mean(),
                    'accuracy_std': metrics_df['accuracy'].std(),
                    'auc_mean': metrics_df['auc'].mean(),
                    'auc_std': metrics_df['auc'].std(),
                    'precision_mean': metrics_df['precision'].mean(),
                    'precision_std': metrics_df['precision'].std(),
                    'recall_mean': metrics_df['recall'].mean(),
                    'recall_std': metrics_df['recall'].std(),
                    'f1_mean': metrics_df['f1_score'].mean(),
                    'f1_std': metrics_df['f1_score'].std(),
                    'training_time_mean': np.mean(training_times[model_name]),
                    'training_time_std': np.std(training_times[model_name])
                }

                final_results[model_name] = avg_metrics

                print(f"{model_name}:")
                print(f"  Accuracy: {avg_metrics['accuracy_mean']:.3f} ± {avg_metrics['accuracy_std']:.3f}")
                print(f"  AUC: {avg_metrics['auc_mean']:.3f} ± {avg_metrics['auc_std']:.3f}")
                print(f"  Precision: {avg_metrics['precision_mean']:.3f} ± {avg_metrics['precision_std']:.3f}")
                print(f"  Recall: {avg_metrics['recall_mean']:.3f} ± {avg_metrics['recall_std']:.3f}")
                print(f"  F1-Score: {avg_metrics['f1_mean']:.3f} ± {avg_metrics['f1_std']:.3f}")
                print(f"  Training Time: {avg_metrics['training_time_mean']:.2f}s ± {avg_metrics['training_time_std']:.2f}s")

        # Train final models on full dataset
        print(f"\n Training final models on full dataset...")
        Path(model_dir).mkdir(parents=True, exist_ok=True)

        final_models = {}
        for model_name, train_func in model_functions.items():
            try:
                model_results = train_func(X, y, X, y)
                model_file = Path(model_dir) / f"{symbol}_{model_name}.joblib"

                model_package = {
                    'model': model_results['model'],
                    'scaler': model_results.get('scaler'),
                    'feature_columns': feature_columns,
                    'symbol': symbol,
                    'model_type': model_name,
                    'cv_results': final_results[model_name],
                    'training_time': model_results.get('training_time', 0)
                }

                joblib.dump(model_package, model_file)
                final_models[model_name] = model_package
                print(f"  Saved {model_name} to {model_file}")

            except Exception as e:
                print(f"  Failed to save {model_name}: {e}")

        # Find best model
        best_model = max(final_results.keys(),
                        key=lambda x: final_results[x]['accuracy_mean'])
        best_accuracy = final_results[best_model]['accuracy_mean']

        print(f"\n COMPREHENSIVE TRAINING COMPLETE FOR {symbol}")
        print(f" Best model: {best_model} (Accuracy: {best_accuracy:.3f})")
        print(f" Total models trained: {len(final_models)}")

        return {
            'symbol': symbol,
            'cv_results': final_results,
            'final_models': final_models,
            'best_model': best_model,
            'best_accuracy': best_accuracy,
            'total_models': len(final_models)
        }

    except Exception as e:
        logger.error(f"Comprehensive training failed for {symbol}: {e}")
        raise

def train_models(symbol: str,
    """
    Train multiple models for a stock using time series cross-validation.
    
    Args:
        symbol: Stock symbol
        data_dir: Directory containing processed data
        model_dir: Directory to save trained models
        n_splits: Number of time series splits for cross-validation
        
    Returns:
        Dictionary with training results
    """
    print(f"\n🤖 Training models for {symbol}")
    logger.info("-")
    
    try:
        logger.info(" Loading processed data...")
        df, feature_columns, target_column = load_processed_data(symbol, data_dir)
        X, y, dates = prepare_data_for_training(df, feature_columns, target_column)
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        all_results = {
            'LogisticRegression': [],
            'RandomForest': [],
            'XGBoost': []
        }
        
        print(f" Performing {n_splits}-fold time series cross-validation...")
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            print(f"\n  Fold {fold + 1}/{n_splits}")
            
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            print(f"    Train: {len(X_train)} samples, Test: {len(X_test)} samples")
            
            # Train ALL 10 models for comprehensive comparison
            models = {
                'LogisticRegression': train_logistic_regression(X_train, y_train, X_test, y_test),
                'RandomForest': train_random_forest(X_train, y_train, X_test, y_test),
                'XGBoost': train_xgboost(X_train, y_train, X_test, y_test),
                'NeuralNetwork': train_neural_network(X_train, y_train, X_test, y_test),
                'SVM': train_svm(X_train, y_train, X_test, y_test),
                'GradientBoosting': train_gradient_boosting(X_train, y_train, X_test, y_test),
                'AdaBoost': train_adaboost(X_train, y_train, X_test, y_test),
                'DecisionTree': train_decision_tree(X_train, y_train, X_test, y_test),
                'NaiveBayes': train_naive_bayes(X_train, y_train, X_test, y_test),
                'KNN': train_knn(X_train, y_train, X_test, y_test)
            }
            
            for model_name, model_results in models.items():
                metrics = evaluate_model_performance(model_results, y_test, model_name)
                metrics['fold'] = fold + 1
                all_results[model_name].append(metrics)
                
                print(f"    {model_name}: Acc={metrics['accuracy']:.3f}, "
                      f"Conf={metrics['confidence']:.3f}, AUC={metrics['auc']:.3f}")
        
        print(f"\n CROSS-VALIDATION RESULTS FOR {symbol}")
        logger.info("-")
        
        final_results = {}
        for model_name, fold_results in all_results.items():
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
        
        print(f"\n Training final models on full dataset...")
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        
        # Train ALL models for comprehensive comparison
        final_models = {
            'LogisticRegression': train_logistic_regression(X, y, X, y),
            'RandomForest': train_random_forest(X, y, X, y),
            'XGBoost': train_xgboost(X, y, X, y),
            'NeuralNetwork': train_neural_network(X, y, X, y),
            'SVM': train_svm(X, y, X, y),
            'GradientBoosting': train_gradient_boosting(X, y, X, y),
            'AdaBoost': train_adaboost(X, y, X, y),
            'DecisionTree': train_decision_tree(X, y, X, y),
            'NaiveBayes': train_naive_bayes(X, y, X, y),
            'KNN': train_knn(X, y, X, y)
        }
        
        for model_name, model_results in final_models.items():
            model_file = Path(model_dir) / f"{symbol}_{model_name}.joblib"
            
            model_package = {
                'model': model_results['model'],
                'scaler': model_results.get('scaler'),
                'feature_columns': feature_columns,
                'symbol': symbol,
                'model_type': model_name,
                'cv_results': final_results[model_name]
            }
            
            joblib.dump(model_package, model_file)
            print(f"  Saved {model_name} to {model_file}")
        
        summary = {
            'symbol': symbol,
            'total_samples': len(X),
            'features': len(feature_columns),
            'cv_folds': n_splits,
            'models': final_results,
            'best_model': max(final_results.keys(), 
                            key=lambda k: final_results[k]['accuracy_mean'])
        }
        
        print(f"\n Training complete for {symbol}")
        print(f" Best model: {summary['best_model']} "
              f"(Accuracy: {final_results[summary['best_model']]['accuracy_mean']:.3f})")
        
        return summary
        
    except Exception as e:
        print(f" Error training models for {symbol}: {str(e)}")
        raise

if __name__ == "__main__":
    test_symbol = "AAPL"
    print(f"🧪 Testing model training with {test_symbol}")
    
    try:
        results = train_models(test_symbol)
        print(f"\n Test successful!")
        print(f"Best model: {results['best_model']}")
        
    except Exception as e:
        print(f" Test failed: {str(e)}")
