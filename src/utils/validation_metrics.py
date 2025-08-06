import logging
logger = logging.getLogger(__name__)
"""
Robust Validation Metrics Module
================================

This module provides comprehensive validation metrics for stock prediction models:
- Classification metrics: AUC, precision, recall, F1, confusion matrix
- Regression metrics: R², MAE, RMSE, MAPE
- Confidence calibration analysis
- Feature importance analysis
- Model comparison utilities
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    mean_squared_error, mean_absolute_error, r2_score, brier_score_loss
)

try:
    from sklearn.calibration import calibration_curve, CalibratedClassifierCV
except ImportError:
    def calibration_curve(y_true, y_prob_pos, n_bins=5):
        """Simple calibration curve implementation."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        fraction_of_positives = []
        mean_predicted_value = []

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob_pos >= bin_lower) & (y_prob_pos < bin_upper)
            if in_bin.sum() > 0:
                fraction_of_positives.append(y_true[in_bin].mean())
                mean_predicted_value.append(y_prob_pos[in_bin].mean())
            else:
                fraction_of_positives.append(0)
                mean_predicted_value.append((bin_lower + bin_upper) / 2)

        return np.array(fraction_of_positives), np.array(mean_predicted_value)

class ModelValidator:
    """
    Comprehensive model validation and metrics calculation.
    """
    
    def __init__(self, save_plots: bool = True, output_dir: str = 'outputs/validation'):
        """
        Initialize the validator.
        
        Args:
            save_plots: Whether to save validation plots
            output_dir: Directory to save plots and reports
        """
        self.save_plots = save_plots
        self.output_dir = Path(output_dir)
        if save_plots:
            self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def calculate_classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                       y_pred_proba: Optional[np.ndarray] = None,
                                       model_name: str = "Model") -> Dict[str, float]:
        """
        Calculate comprehensive classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (for positive class)
            model_name: Name of the model for reporting
            
        Returns:
            Dictionary with all classification metrics
        """
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='binary')
        metrics['recall'] = recall_score(y_true, y_pred, average='binary')
        metrics['f1_score'] = f1_score(y_true, y_pred, average='binary')
        
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['positive_predictive_value'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['negative_predictive_value'] = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        if y_pred_proba is not None:
            try:
                metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
            except:
                metrics['auc_roc'] = 0.5
            
            metrics['brier_score'] = brier_score_loss(y_true, y_pred_proba)
            
            metrics['avg_confidence'] = np.mean(np.maximum(y_pred_proba, 1 - y_pred_proba))
            
            correct_mask = (y_pred == y_true)
            if correct_mask.sum() > 0:
                correct_probs = y_pred_proba[correct_mask]
                correct_confidences = np.maximum(correct_probs, 1 - correct_probs)
                metrics['avg_confidence_correct'] = np.mean(correct_confidences)
            else:
                metrics['avg_confidence_correct'] = 0
        
        return metrics
    
    def calculate_regression_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   model_name: str = "Model") -> Dict[str, float]:
        """
        Calculate comprehensive regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model for reporting
            
        Returns:
            Dictionary with all regression metrics
        """
        metrics = {}
        
        metrics['r2_score'] = r2_score(y_true, y_pred)
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        
        non_zero_mask = y_true != 0
        if non_zero_mask.sum() > 0:
            mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
            metrics['mape'] = mape
        else:
            metrics['mape'] = np.inf
        
        metrics['explained_variance'] = 1 - np.var(y_true - y_pred) / np.var(y_true)
        
        direction_true = np.sign(y_true)
        direction_pred = np.sign(y_pred)
        metrics['directional_accuracy'] = np.mean(direction_true == direction_pred)
        
        if len(y_true) > 1:
            correlation = np.corrcoef(y_true, y_pred)[0, 1]
            metrics['correlation'] = correlation if not np.isnan(correlation) else 0
        else:
            metrics['correlation'] = 0
        
        return metrics
    
    def analyze_confidence_calibration(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                                     model_name: str = "Model", n_bins: int = 10) -> Dict[str, Any]:
        """
        Analyze confidence calibration of a classification model.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            n_bins: Number of bins for calibration curve
            
        Returns:
            Dictionary with calibration analysis results
        """
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_pred_proba, n_bins=n_bins
        )
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_pred_proba > bin_lower) & (y_pred_proba <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_pred_proba[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        if self.save_plots:
            plt.figure(figsize=(8, 6))
            plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{model_name}")
            plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
            plt.xlabel("Mean Predicted Probability")
            plt.ylabel("Fraction of Positives")
            plt.title(f"Calibration Curve - {model_name}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plot_file = self.output_dir / f"calibration_curve_{model_name.replace(' ', '_')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
        
        return {
            'expected_calibration_error': ece,
            'fraction_of_positives': fraction_of_positives,
            'mean_predicted_value': mean_predicted_value,
            'brier_score': brier_score_loss(y_true, y_pred_proba)
        }
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            model_name: str = "Model", normalize: bool = True) -> str:
        """
        Plot and save confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            normalize: Whether to normalize the confusion matrix
            
        Returns:
            Path to saved plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = f'Normalized Confusion Matrix - {model_name}'
        else:
            fmt = 'd'
            title = f'Confusion Matrix - {model_name}'
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title(title)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        plot_file = self.output_dir / f"confusion_matrix_{model_name.replace(' ', '_')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_file)
    
    def plot_roc_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                      model_name: str = "Model") -> str:
        """
        Plot and save ROC curve.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            
        Returns:
            Path to saved plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_file = self.output_dir / f"roc_curve_{model_name.replace(' ', '_')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_file)
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                                   model_name: str = "Model") -> str:
        """
        Plot and save Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            
        Returns:
            Path to saved plot
        """
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label=f'{model_name}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_file = self.output_dir / f"pr_curve_{model_name.replace(' ', '_')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_file)
    
    def comprehensive_model_evaluation(self, y_true: np.ndarray, y_pred: np.ndarray,
                                     y_pred_proba: Optional[np.ndarray] = None,
                                     model_name: str = "Model",
                                     task_type: str = "classification") -> Dict[str, Any]:
        """
        Perform comprehensive model evaluation.
        
        Args:
            y_true: True values/labels
            y_pred: Predicted values/labels
            y_pred_proba: Predicted probabilities (for classification)
            model_name: Name of the model
            task_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with comprehensive evaluation results
        """
        results = {
            'model_name': model_name,
            'task_type': task_type,
            'sample_size': len(y_true)
        }
        
        if task_type == 'classification':
            results['classification_metrics'] = self.calculate_classification_metrics(
                y_true, y_pred, y_pred_proba, model_name
            )
            
            if y_pred_proba is not None and self.save_plots:
                results['plots'] = {
                    'confusion_matrix': self.plot_confusion_matrix(y_true, y_pred, model_name),
                    'roc_curve': self.plot_roc_curve(y_true, y_pred_proba, model_name),
                    'pr_curve': self.plot_precision_recall_curve(y_true, y_pred_proba, model_name)
                }
                
                results['calibration'] = self.analyze_confidence_calibration(
                    y_true, y_pred_proba, model_name
                )
        
        elif task_type == 'regression':
            results['regression_metrics'] = self.calculate_regression_metrics(
                y_true, y_pred, model_name
            )
            
            if self.save_plots:
                results['plots'] = {
                    'scatter_plot': self.plot_regression_scatter(y_true, y_pred, model_name),
                    'residuals_plot': self.plot_residuals(y_true, y_pred, model_name)
                }
        
        return results
    
    def plot_regression_scatter(self, y_true: np.ndarray, y_pred: np.ndarray,
                              model_name: str = "Model") -> str:
        """Plot actual vs predicted scatter plot for regression."""
        plt.figure(figsize=(8, 6))
        plt.scatter(y_true, y_pred, alpha=0.6)
        
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
        
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Actual vs Predicted - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        r2 = r2_score(y_true, y_pred)
        plt.text(0.05, 0.95, f'R² = {r2:.3f}', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plot_file = self.output_dir / f"scatter_plot_{model_name.replace(' ', '_')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_file)
    
    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray,
                      model_name: str = "Model") -> str:
        """Plot residuals for regression analysis."""
        residuals = y_true - y_pred
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.scatter(y_pred, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title(f'Residuals vs Predicted - {model_name}')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title(f'Residuals Distribution - {model_name}')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_file = self.output_dir / f"residuals_{model_name.replace(' ', '_')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(plot_file)
    
    def compare_models(self, model_results: List[Dict[str, Any]],
                      metric: str = 'accuracy') -> pd.DataFrame:
        """
        Compare multiple models based on a specific metric.
        
        Args:
            model_results: List of model evaluation results
            metric: Metric to compare (e.g., 'accuracy', 'r2_score')
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for result in model_results:
            model_name = result['model_name']
            task_type = result['task_type']
            
            if task_type == 'classification' and 'classification_metrics' in result:
                metrics = result['classification_metrics']
            elif task_type == 'regression' and 'regression_metrics' in result:
                metrics = result['regression_metrics']
            else:
                continue
            
            row = {'model_name': model_name, 'task_type': task_type}
            row.update(metrics)
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        if metric in df.columns:
            ascending = metric in ['mae', 'mse', 'rmse', 'brier_score']  # Lower is better
            df = df.sort_values(metric, ascending=ascending)
        
        return df
    
    def generate_validation_report(self, model_results: List[Dict[str, Any]],
                                 output_file: Optional[str] = None) -> str:
        """
        Generate a comprehensive validation report.
        
        Args:
            model_results: List of model evaluation results
            output_file: Path to save the report
            
        Returns:
            Path to the generated report
        """
        if output_file is None:
            output_file = self.output_dir / "validation_report.txt"

        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        lines = []
        lines.append("COMPREHENSIVE MODEL VALIDATION REPORT")
        lines.append("=" * 60)
        lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        
        classification_results = [r for r in model_results if r['task_type'] == 'classification']
        regression_results = [r for r in model_results if r['task_type'] == 'regression']
        
        if classification_results:
            lines.append(" CLASSIFICATION MODELS")
            lines.append("-" * 40)
            
            for result in classification_results:
                model_name = result['model_name']
                metrics = result['classification_metrics']
                
                lines.append(f"\n {model_name}:")
                lines.append(f"   Accuracy: {metrics['accuracy']:.3f}")
                lines.append(f"   Precision: {metrics['precision']:.3f}")
                lines.append(f"   Recall: {metrics['recall']:.3f}")
                lines.append(f"   F1-Score: {metrics['f1_score']:.3f}")
                lines.append(f"   AUC-ROC: {metrics.get('auc_roc', 'N/A')}")
                lines.append(f"   Avg Confidence: {metrics.get('avg_confidence', 'N/A')}")
                
                if 'calibration' in result:
                    cal = result['calibration']
                    lines.append(f"   Expected Calibration Error: {cal['expected_calibration_error']:.3f}")
        
        if regression_results:
            lines.append("\n\n REGRESSION MODELS")
            lines.append("-" * 40)
            
            for result in regression_results:
                model_name = result['model_name']
                metrics = result['regression_metrics']
                
                lines.append(f"\n {model_name}:")
                lines.append(f"   R² Score: {metrics['r2_score']:.3f}")
                lines.append(f"   MAE: {metrics['mae']:.4f}")
                lines.append(f"   RMSE: {metrics['rmse']:.4f}")
                lines.append(f"   MAPE: {metrics['mape']:.2f}%")
                lines.append(f"   Directional Accuracy: {metrics['directional_accuracy']:.3f}")
                lines.append(f"   Correlation: {metrics['correlation']:.3f}")
        
        if len(model_results) > 1:
            lines.append("\n\n MODEL COMPARISON")
            lines.append("-" * 40)
            
            if classification_results:
                comp_df = self.compare_models(classification_results, 'accuracy')
                lines.append("\nClassification Models (by Accuracy):")
                lines.append(comp_df[['model_name', 'accuracy', 'auc_roc', 'f1_score']].to_string(index=False))
            
            if regression_results:
                comp_df = self.compare_models(regression_results, 'r2_score')
                lines.append("\nRegression Models (by R² Score):")
                lines.append(comp_df[['model_name', 'r2_score', 'mae', 'directional_accuracy']].to_string(index=False))
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        return str(output_file)

def validate_classification_model(y_true, y_pred, y_pred_proba=None, model_name="Model", 
                                save_plots=True, output_dir='outputs/validation'):
    """Quick classification model validation."""
    validator = ModelValidator(save_plots=save_plots, output_dir=output_dir)
    return validator.comprehensive_model_evaluation(
        y_true, y_pred, y_pred_proba, model_name, 'classification'
    )

def validate_regression_model(y_true, y_pred, model_name="Model", 
                            save_plots=True, output_dir='outputs/validation'):
    """Quick regression model validation."""
    validator = ModelValidator(save_plots=save_plots, output_dir=output_dir)
    return validator.comprehensive_model_evaluation(
        y_true, y_pred, None, model_name, 'regression'
    )

if __name__ == "__main__":
    logger.debug("🧪 Testing validation metrics module...")
    
    np.random.seed(42)
    n_samples = 1000
    
    y_true_class = np.random.binomial(1, 0.6, n_samples)
    y_pred_proba_class = np.random.beta(2, 2, n_samples)
    y_pred_class = (y_pred_proba_class > 0.5).astype(int)
    
    y_true_reg = np.random.normal(0, 0.02, n_samples)
    y_pred_reg = y_true_reg + np.random.normal(0, 0.01, n_samples)
    
    validator = ModelValidator(save_plots=False)
    
    class_results = validator.comprehensive_model_evaluation(
        y_true_class, y_pred_class, y_pred_proba_class, "Test Classification", "classification"
    )
    
    reg_results = validator.comprehensive_model_evaluation(
        y_true_reg, y_pred_reg, None, "Test Regression", "regression"
    )
    
    logger.info(" Classification validation complete:")
    print(f"   Accuracy: {class_results['classification_metrics']['accuracy']:.3f}")
    print(f"   AUC: {class_results['classification_metrics']['auc_roc']:.3f}")
    
    logger.info(" Regression validation complete:")
    print(f"   R² Score: {reg_results['regression_metrics']['r2_score']:.3f}")
    print(f"   MAE: {reg_results['regression_metrics']['mae']:.4f}")
    
    report_path = validator.generate_validation_report([class_results, reg_results])
    print(f" Validation report saved to: {report_path}")
