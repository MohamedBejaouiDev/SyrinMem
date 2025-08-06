import logging
logger = logging.getLogger(__name__)
"""
Confidence-Based Filtering System
=================================

This module implements advanced confidence-based filtering for trading signals:
1. Calibrated probability thresholds for high-certainty predictions
2. Multi-level confidence filtering (60%, 70%, 80%+)
3. Risk-adjusted signal generation
4. Performance analysis by confidence level
5. Trading signal optimization
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt

import sys
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

class ConfidenceFilter:
    """
    Advanced confidence-based filtering for trading signals.
    """
    
    def __init__(self, confidence_levels: List[float] = [0.5, 0.6, 0.7, 0.8, 0.9]):
        """
        Initialize confidence filter.
        
        Args:
            confidence_levels: List of confidence thresholds to test
        """
        self.confidence_levels = confidence_levels
        self.calibration_results = {}
        
    def calibrate_model_probabilities(self, model: Any, X_train: pd.DataFrame, 
                                    y_train: pd.Series, method: str = 'isotonic') -> Any:
        """
        Calibrate model probabilities for better confidence estimates.
        
        Args:
            model: Trained model
            X_train: Training features
            y_train: Training targets
            method: Calibration method ('isotonic' or 'sigmoid')
            
        Returns:
            Calibrated model
        """
        print(f"    Calibrating probabilities using {method} method...")
        
        calibrated_model = CalibratedClassifierCV(
            model, 
            method=method, 
            cv=TimeSeriesSplit(n_splits=3)
        )
        
        calibrated_model.fit(X_train, y_train)
        
        return calibrated_model
    
    def analyze_calibration_quality(self, y_true: np.ndarray, y_proba: np.ndarray,
                                  model_name: str = "Model") -> Dict[str, Any]:
        """
        Analyze the quality of probability calibration.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            model_name: Name of the model
            
        Returns:
            Dictionary with calibration analysis
        """
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_proba, n_bins=10
        )
        
        bin_boundaries = np.linspace(0, 1, 11)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_proba[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        reliability = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
        
        return {
            'expected_calibration_error': ece,
            'reliability': reliability,
            'fraction_of_positives': fraction_of_positives,
            'mean_predicted_value': mean_predicted_value,
            'is_well_calibrated': ece < 0.1  # ECE < 10% is considered well-calibrated
        }
    
    def filter_predictions_by_confidence(self, predictions: np.ndarray, 
                                       probabilities: np.ndarray,
                                       confidence_threshold: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Filter predictions based on confidence threshold.
        
        Args:
            predictions: Model predictions
            probabilities: Model probabilities (for positive class)
            confidence_threshold: Minimum confidence level
            
        Returns:
            Tuple of (filtered_predictions, filtered_probabilities, confidence_mask)
        """
        confidence = np.abs(probabilities - 0.5) * 2  # Scale to [0, 1]
        
        
        confidence_mask = confidence >= confidence_threshold
        
        filtered_predictions = predictions[confidence_mask]
        filtered_probabilities = probabilities[confidence_mask]
        
        return filtered_predictions, filtered_probabilities, confidence_mask
    
    def evaluate_confidence_levels(self, model: Any, X_test: pd.DataFrame, 
                                 y_test: pd.Series, model_name: str = "Model") -> Dict[str, Any]:
        """
        Evaluate model performance at different confidence levels.
        
        Args:
            model: Trained model (should have predict_proba method)
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            
        Returns:
            Dictionary with performance at each confidence level
        """
        print(f"\n CONFIDENCE LEVEL ANALYSIS FOR {model_name}")
        logger.info("-")
        
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        
        calibration_analysis = self.analyze_calibration_quality(
            y_test.values, probabilities, model_name
        )
        
        print(f"    Calibration Quality:")
        print(f"      ECE: {calibration_analysis['expected_calibration_error']:.3f}")
        print(f"      Well Calibrated: {calibration_analysis['is_well_calibrated']}")
        
        confidence_results = {}
        
        for conf_level in self.confidence_levels:
            filtered_pred, filtered_proba, conf_mask = self.filter_predictions_by_confidence(
                predictions, probabilities, conf_level
            )
            
            if len(filtered_pred) == 0:
                confidence_results[conf_level] = {
                    'coverage': 0.0,
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'auc': 0.0,
                    'samples': 0,
                    'avg_confidence': 0.0
                }
                continue
            
            y_test_filtered = y_test.iloc[conf_mask]
            
            coverage = len(filtered_pred) / len(predictions)
            accuracy = accuracy_score(y_test_filtered, filtered_pred)
            precision = precision_score(y_test_filtered, filtered_pred, zero_division=0)
            recall = recall_score(y_test_filtered, filtered_pred, zero_division=0)
            
            if len(np.unique(y_test_filtered)) > 1:
                auc = roc_auc_score(y_test_filtered, filtered_proba)
            else:
                auc = 0.0
            
            confidence_values = np.abs(filtered_proba - 0.5) * 2
            avg_confidence = np.mean(confidence_values)
            
            confidence_results[conf_level] = {
                'coverage': coverage,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'auc': auc,
                'samples': len(filtered_pred),
                'avg_confidence': avg_confidence
            }
            
            print(f"    Confidence ≥{conf_level:.0%}: "
                  f"Coverage={coverage:.1%}, Accuracy={accuracy:.3f}, Samples={len(filtered_pred)}")
        
        return {
            'model_name': model_name,
            'calibration_analysis': calibration_analysis,
            'confidence_results': confidence_results,
            'total_samples': len(predictions)
        }
    
    def generate_trading_signals(self, model: Any, X_data: pd.DataFrame,
                               confidence_threshold: float = 0.7,
                               min_probability: float = 0.6) -> pd.DataFrame:
        """
        Generate trading signals with confidence filtering.
        
        Args:
            model: Trained model
            X_data: Feature data
            confidence_threshold: Minimum confidence for signals
            min_probability: Minimum probability for BUY signals
            
        Returns:
            DataFrame with trading signals
        """
        predictions = model.predict(X_data)
        probabilities = model.predict_proba(X_data)[:, 1]
        
        confidence = np.abs(probabilities - 0.5) * 2
        
        signals = []
        
        for i in range(len(predictions)):
            pred = predictions[i]
            prob = probabilities[i]
            conf = confidence[i]
            
            if conf < confidence_threshold:
                signal = 'HOLD'  # Low confidence
                reason = f'Low confidence ({conf:.2f})'
            elif pred == 1 and prob >= min_probability:
                signal = 'BUY'
                reason = f'High confidence BUY (p={prob:.2f}, conf={conf:.2f})'
            elif pred == 0 and prob <= (1 - min_probability):
                signal = 'SELL'
                reason = f'High confidence SELL (p={prob:.2f}, conf={conf:.2f})'
            else:
                signal = 'HOLD'
                reason = f'Uncertain prediction (p={prob:.2f}, conf={conf:.2f})'
            
            signals.append({
                'prediction': pred,
                'probability': prob,
                'confidence': conf,
                'signal': signal,
                'reason': reason
            })
        
        return pd.DataFrame(signals)
    
    def optimize_confidence_threshold(self, model: Any, X_test: pd.DataFrame, 
                                    y_test: pd.Series, 
                                    target_coverage: float = 0.3) -> Dict[str, Any]:
        """
        Find optimal confidence threshold for a target coverage level.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            target_coverage: Target coverage percentage (e.g., 0.3 for 30%)
            
        Returns:
            Dictionary with optimization results
        """
        print(f"\n OPTIMIZING CONFIDENCE THRESHOLD FOR {target_coverage:.0%} COVERAGE")
        logger.info("-")
        
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        
        test_thresholds = np.arange(0.5, 0.95, 0.05)
        optimization_results = []
        
        for threshold in test_thresholds:
            filtered_pred, filtered_proba, conf_mask = self.filter_predictions_by_confidence(
                predictions, probabilities, threshold
            )
            
            if len(filtered_pred) == 0:
                continue
            
            coverage = len(filtered_pred) / len(predictions)
            y_test_filtered = y_test.iloc[conf_mask]
            accuracy = accuracy_score(y_test_filtered, filtered_pred)
            
            optimization_results.append({
                'threshold': threshold,
                'coverage': coverage,
                'accuracy': accuracy,
                'samples': len(filtered_pred)
            })
        
        if not optimization_results:
            return {'error': 'No valid thresholds found'}
        
        opt_df = pd.DataFrame(optimization_results)
        coverage_diff = np.abs(opt_df['coverage'] - target_coverage)
        best_idx = coverage_diff.idxmin()
        
        optimal_result = opt_df.iloc[best_idx]
        
        print(f"    Optimal threshold: {optimal_result['threshold']:.2f}")
        print(f"    Coverage: {optimal_result['coverage']:.1%}")
        print(f"    Accuracy: {optimal_result['accuracy']:.3f}")
        print(f"    Samples: {optimal_result['samples']}")
        
        return {
            'optimal_threshold': optimal_result['threshold'],
            'achieved_coverage': optimal_result['coverage'],
            'achieved_accuracy': optimal_result['accuracy'],
            'samples': optimal_result['samples'],
            'all_results': optimization_results
        }
    
    def comprehensive_confidence_analysis(self, model: Any, X_test: pd.DataFrame, 
                                        y_test: pd.Series, model_name: str = "Model") -> Dict[str, Any]:
        """
        Perform comprehensive confidence analysis.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            
        Returns:
            Dictionary with comprehensive confidence analysis
        """
        print(f"\n COMPREHENSIVE CONFIDENCE ANALYSIS")
        logger.info("=")
        
        confidence_evaluation = self.evaluate_confidence_levels(model, X_test, y_test, model_name)
        
        coverage_targets = [0.2, 0.3, 0.4, 0.5]
        optimization_results = {}
        
        for target in coverage_targets:
            opt_result = self.optimize_confidence_threshold(model, X_test, y_test, target)
            if 'error' not in opt_result:
                optimization_results[f'{target:.0%}_coverage'] = opt_result
        
        sample_signals = self.generate_trading_signals(model, X_test.head(100))
        signal_distribution = sample_signals['signal'].value_counts()
        
        print(f"\n SAMPLE TRADING SIGNALS (first 100 predictions):")
        for signal, count in signal_distribution.items():
            print(f"   {signal}: {count} ({count/len(sample_signals):.1%})")
        
        return {
            'confidence_evaluation': confidence_evaluation,
            'optimization_results': optimization_results,
            'sample_signals': sample_signals,
            'signal_distribution': signal_distribution.to_dict()
        }

def test_confidence_filtering() -> Dict[str, Any]:
    """
    Test confidence filtering on a sample model.
    
    Returns:
        Dictionary with confidence filtering results
    """
    logger.debug("🧪 Testing confidence-based filtering...")
    
    
    np.random.seed(42)
    n_samples = 1000
    
    true_labels = np.random.binomial(1, 0.6, n_samples)
    
    base_proba = np.random.beta(2, 2, n_samples)
    probabilities = np.where(true_labels == 1, 
                           base_proba * 0.7 + 0.3,  # Higher proba for positive class
                           base_proba * 0.7)        # Lower proba for negative class
    
    probabilities = np.clip(probabilities, 0.01, 0.99)
    
    predictions = (probabilities > 0.5).astype(int)
    
    class MockModel:
        def predict(self, X):
            return predictions[:len(X)]
        
        def predict_proba(self, X):
            proba_array = np.column_stack([1 - probabilities[:len(X)], probabilities[:len(X)]])
            return proba_array
    
    X_test = pd.DataFrame(np.random.randn(n_samples, 10))
    y_test = pd.Series(true_labels)
    
    confidence_filter = ConfidenceFilter()
    mock_model = MockModel()
    
    results = confidence_filter.comprehensive_confidence_analysis(
        mock_model, X_test, y_test, "MockModel"
    )
    
    return results

if __name__ == "__main__":
    logger.debug("🧪 Testing confidence-based filtering system...")
    
    try:
        results = test_confidence_filtering()
        
        print(f"\n Confidence filtering test complete!")
        
        conf_eval = results['confidence_evaluation']
        print(f"\n KEY FINDINGS:")
        print(f"    Model is well calibrated: {conf_eval['calibration_analysis']['is_well_calibrated']}")
        print(f"    ECE: {conf_eval['calibration_analysis']['expected_calibration_error']:.3f}")
        
        if results['optimization_results']:
            print(f"\n OPTIMAL THRESHOLDS:")
            for target, opt_result in results['optimization_results'].items():
                print(f"   {target}: threshold={opt_result['optimal_threshold']:.2f}, "
                      f"accuracy={opt_result['achieved_accuracy']:.3f}")
        
    except Exception as e:
        print(f" Confidence filtering test failed: {e}")
