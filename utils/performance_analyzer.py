import logging
logger = logging.getLogger(__name__)
"""
Performance Analysis Module
==========================

This module analyzes model performance across all trained stocks and identifies
the best performing models for deployment.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
from typing import Dict, List, Tuple

def load_model_results(model_dir: str = 'models') -> Dict:
    """
    Load all trained models and extract their performance metrics.
    
    Args:
        model_dir: Directory containing trained models
        
    Returns:
        Dictionary with model performance data
    """
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}")
    
    results = {}
    model_files = list(model_path.glob("*.joblib"))
    
    print(f" Loading {len(model_files)} trained models...")
    
    for model_file in model_files:
        try:
            filename = model_file.stem
            parts = filename.split('_')
            if len(parts) >= 2:
                symbol = parts[0]
                model_type = '_'.join(parts[1:])
                
                model_package = joblib.load(model_file)
                
                cv_results = model_package.get('cv_results', {})
                
                if symbol not in results:
                    results[symbol] = {}
                
                results[symbol][model_type] = {
                    'accuracy_mean': cv_results.get('accuracy_mean', 0),
                    'accuracy_std': cv_results.get('accuracy_std', 0),
                    'confidence_mean': cv_results.get('confidence_mean', 0),
                    'confidence_std': cv_results.get('confidence_std', 0),
                    'auc_mean': cv_results.get('auc_mean', 0),
                    'auc_std': cv_results.get('auc_std', 0),
                    'precision_mean': cv_results.get('precision_mean', 0),
                    'recall_mean': cv_results.get('recall_mean', 0),
                    'f1_score_mean': cv_results.get('f1_score_mean', 0),
                    'model_file': str(model_file)
                }
                
        except Exception as e:
            print(f"  Error loading {model_file}: {str(e)}")
    
    print(f" Loaded results for {len(results)} stocks")
    return results

def analyze_model_performance(results: Dict) -> pd.DataFrame:
    """
    Analyze and rank model performance across all stocks.
    
    Args:
        results: Dictionary with model performance data
        
    Returns:
        DataFrame with performance analysis
    """
    performance_data = []
    
    for symbol, models in results.items():
        for model_type, metrics in models.items():
            performance_data.append({
                'symbol': symbol,
                'model_type': model_type,
                'accuracy': metrics['accuracy_mean'],
                'accuracy_std': metrics['accuracy_std'],
                'confidence': metrics['confidence_mean'],
                'confidence_std': metrics['confidence_std'],
                'auc': metrics['auc_mean'],
                'auc_std': metrics['auc_std'],
                'precision': metrics['precision_mean'],
                'recall': metrics['recall_mean'],
                'f1_score': metrics['f1_score_mean'],
                'model_file': metrics['model_file']
            })
    
    df = pd.DataFrame(performance_data)
    
    df['accuracy_confidence_score'] = (df['accuracy'] + df['confidence']) / 2
    df['overall_score'] = (df['accuracy'] * 0.4 + df['confidence'] * 0.3 + df['auc'] * 0.3)
    
    return df

def categorize_stocks(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Categorize stocks based on performance criteria.
    
    Args:
        df: DataFrame with performance metrics
        
    Returns:
        Dictionary with categorized stocks
    """
    categories = {
        'excellent': [],  # Accuracy >60%, Confidence >60%
        'good': [],       # Accuracy >55%, Confidence >57%
        'weak': []        # Accuracy <55%
    }
    
    best_models = df.loc[df.groupby('symbol')['overall_score'].idxmax()]
    
    for _, row in best_models.iterrows():
        symbol = row['symbol']
        accuracy = row['accuracy']
        confidence = row['confidence']
        
        if accuracy > 0.60 and confidence > 0.60:
            categories['excellent'].append(symbol)
        elif accuracy > 0.55 and confidence > 0.57:
            categories['good'].append(symbol)
        else:
            categories['weak'].append(symbol)
    
    return categories

def identify_best_features(model_dir: str = 'models') -> Dict:
    """
    Identify the most important features across all models.
    
    Args:
        model_dir: Directory containing trained models
        
    Returns:
        Dictionary with feature importance analysis
    """
    feature_importance = {}
    model_path = Path(model_dir)
    
    for model_file in model_path.glob("*RandomForest.joblib"):
        try:
            model_package = joblib.load(model_file)
            model = model_package['model']
            feature_columns = model_package['feature_columns']
            
            if hasattr(model, 'feature_importances_'):
                for feature, importance in zip(feature_columns, model.feature_importances_):
                    if feature not in feature_importance:
                        feature_importance[feature] = []
                    feature_importance[feature].append(importance)
        except:
            continue
    
    avg_importance = {}
    for feature, importances in feature_importance.items():
        avg_importance[feature] = np.mean(importances)
    
    sorted_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
    
    return {
        'top_features': sorted_features[:20],
        'feature_count': len(sorted_features),
        'total_importance': sum(avg_importance.values())
    }

def generate_performance_report(results: Dict, output_dir: str = 'outputs') -> str:
    """
    Generate a comprehensive performance report.
    
    Args:
        results: Dictionary with model performance data
        output_dir: Directory to save the report
        
    Returns:
        Path to the generated report
    """
    df = analyze_model_performance(results)
    categories = categorize_stocks(df)
    feature_analysis = identify_best_features()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("STOCK PREDICTION MODEL PERFORMANCE REPORT")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    total_stocks = len(df['symbol'].unique())
    total_models = len(df)
    avg_accuracy = df['accuracy'].mean()
    avg_confidence = df['confidence'].mean()
    
    report_lines.append(" OVERALL SUMMARY")
    report_lines.append("-" * 40)
    report_lines.append(f"Total stocks analyzed: {total_stocks}")
    report_lines.append(f"Total models trained: {total_models}")
    report_lines.append(f"Average accuracy: {avg_accuracy:.1%}")
    report_lines.append(f"Average confidence: {avg_confidence:.1%}")
    report_lines.append("")
    
    report_lines.append(" STOCK CATEGORIZATION")
    report_lines.append("-" * 40)
    report_lines.append(f" Excellent stocks (Acc>60%, Conf>60%): {len(categories['excellent'])}")
    for stock in categories['excellent']:
        best_model = df[df['symbol'] == stock].loc[df[df['symbol'] == stock]['overall_score'].idxmax()]
        report_lines.append(f"   {stock}: {best_model['accuracy']:.1%} acc, {best_model['confidence']:.1%} conf ({best_model['model_type']})")
    
    report_lines.append(f"\n Good stocks (Acc>55%, Conf>57%): {len(categories['good'])}")
    for stock in categories['good']:
        best_model = df[df['symbol'] == stock].loc[df[df['symbol'] == stock]['overall_score'].idxmax()]
        report_lines.append(f"   {stock}: {best_model['accuracy']:.1%} acc, {best_model['confidence']:.1%} conf ({best_model['model_type']})")
    
    report_lines.append(f"\n  Weak stocks (Acc<55%): {len(categories['weak'])}")
    for stock in categories['weak']:
        best_model = df[df['symbol'] == stock].loc[df[df['symbol'] == stock]['overall_score'].idxmax()]
        report_lines.append(f"   {stock}: {best_model['accuracy']:.1%} acc, {best_model['confidence']:.1%} conf ({best_model['model_type']})")
    
    report_lines.append("\n🤖 MODEL TYPE PERFORMANCE")
    report_lines.append("-" * 40)
    model_performance = df.groupby('model_type').agg({
        'accuracy': ['mean', 'std'],
        'confidence': ['mean', 'std'],
        'auc': ['mean', 'std']
    }).round(3)
    
    for model_type in df['model_type'].unique():
        model_data = df[df['model_type'] == model_type]
        report_lines.append(f"{model_type}:")
        report_lines.append(f"  Accuracy: {model_data['accuracy'].mean():.1%} ± {model_data['accuracy'].std():.1%}")
        report_lines.append(f"  Confidence: {model_data['confidence'].mean():.1%} ± {model_data['confidence'].std():.1%}")
        report_lines.append(f"  AUC: {model_data['auc'].mean():.3f} ± {model_data['auc'].std():.3f}")
    
    report_lines.append("\n TOP PREDICTIVE FEATURES")
    report_lines.append("-" * 40)
    for i, (feature, importance) in enumerate(feature_analysis['top_features'][:15]):
        report_lines.append(f"{i+1:2d}. {feature}: {importance:.4f}")
    
    deployment_ready = categories['excellent'] + categories['good']
    report_lines.append("\n DEPLOYMENT RECOMMENDATIONS")
    report_lines.append("-" * 40)
    report_lines.append(f"Ready for deployment: {len(deployment_ready)} stocks")
    report_lines.append(f"Stocks: {', '.join(deployment_ready)}")
    
    report_file = output_path / "performance_report.txt"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    df.to_csv(output_path / "detailed_performance.csv", index=False)
    
    for category, stocks in categories.items():
        category_file = output_path / f"{category}_stocks.csv"
        if stocks:
            category_df = df[df['symbol'].isin(stocks)].groupby('symbol').apply(
                lambda x: x.loc[x['overall_score'].idxmax()]
            ).reset_index(drop=True)
            category_df.to_csv(category_file, index=False)
    
    print(f" Performance report saved to {report_file}")
    print(f" Detailed data saved to {output_path}")
    
    return str(report_file)

def analyze_performance() -> Dict:
    """
    Main function to analyze all model performance.
    
    Returns:
        Dictionary with analysis results
    """
    logger.info("\n ANALYZING MODEL PERFORMANCE")
    logger.info("=")
    
    try:
        results = load_model_results()
        
        df = analyze_model_performance(results)
        categories = categorize_stocks(df)
        
        report_file = generate_performance_report(results)
        
        print(f"\n ANALYSIS COMPLETE")
        logger.info("-")
        print(f" Excellent stocks: {len(categories['excellent'])}")
        print(f" Good stocks: {len(categories['good'])}")
        print(f"  Weak stocks: {len(categories['weak'])}")
        print(f" Deployment ready: {len(categories['excellent'] + categories['good'])}")
        
        return {
            'categories': categories,
            'performance_df': df,
            'report_file': report_file,
            'summary': {
                'total_stocks': len(df['symbol'].unique()),
                'excellent_count': len(categories['excellent']),
                'good_count': len(categories['good']),
                'weak_count': len(categories['weak']),
                'deployment_ready': len(categories['excellent'] + categories['good'])
            }
        }
        
    except Exception as e:
        print(f" Error in performance analysis: {str(e)}")
        raise

if __name__ == "__main__":
    logger.debug("🧪 Testing performance analysis...")
    
    try:
        results = analyze_performance()
        print(f"\n Analysis successful!")
        print(f"Found {results['summary']['deployment_ready']} deployment-ready stocks")
        
    except Exception as e:
        print(f" Analysis failed: {str(e)}")
