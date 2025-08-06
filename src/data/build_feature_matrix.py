import logging
logger = logging.getLogger(__name__)
"""
Feature Matrix Builder
=====================

This module combines all feature engineering steps to create the final feature matrix
for machine learning models. It handles the complete pipeline from raw stock data
to clean, engineered features ready for model training.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from features.core_indicators import calculate_all_core_indicators, get_feature_columns
from features.clean_features import clean_and_enhance_features

def load_stock_data(symbol: str, data_dir: str = 'data/raw') -> pd.DataFrame:
    """
    Load stock data for a given symbol.
    
    Args:
        symbol: Stock symbol (e.g., 'AAPL')
        data_dir: Directory containing the CSV files
        
    Returns:
        DataFrame with stock data
    """
    file_path = Path(data_dir) / f"{symbol}.csv"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    
    return df

def validate_data(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Validate and clean the input data.
    
    Args:
        df: Input DataFrame
        symbol: Stock symbol for error messages
        
    Returns:
        Cleaned DataFrame
    """
    required_columns = ['date', 'open', 'high', 'low', 'close', 'volume']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(f"Missing required columns for {symbol}: {missing_columns}")
    
    initial_rows = len(df)
    df = df.dropna(subset=['open', 'high', 'low', 'close', 'volume'])
    
    if len(df) < initial_rows:
        print(f"  Removed {initial_rows - len(df)} rows with missing data for {symbol}")
    
    price_columns = ['open', 'high', 'low', 'close']
    for col in price_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
    
    df = df.dropna(subset=price_columns + ['volume'])
    
    df = df.sort_values('date').reset_index(drop=True)
    
    if len(df) < 50:
        raise ValueError(f"Insufficient data for {symbol}: only {len(df)} rows")
    
    if (df[price_columns] <= 0).any().any():
        print(f"  Found non-positive prices in {symbol}, filtering...")
        df = df[(df[price_columns] > 0).all(axis=1)]
    
    return df

def create_target_labels(df: pd.DataFrame, 
                        target_column: str = 'close',
                        forward_periods: int = 3,
                        threshold: float = 0.004) -> pd.DataFrame:
    """
    Create target labels for prediction.
    
    Args:
        df: Input DataFrame
        target_column: Column to use for target calculation
        forward_periods: Number of periods to look forward
        threshold: Minimum return threshold for positive label
        
    Returns:
        DataFrame with target labels
    """
    result = df.copy()
    
    result['forward_return'] = (
        result[target_column].shift(-forward_periods) / result[target_column] - 1
    )
    
    result['target'] = (result['forward_return'] > threshold).astype(int)
    
    result['target_strong'] = (result['forward_return'] > threshold * 2).astype(int)
    result['target_regression'] = result['forward_return']
    
    return result

def filter_noisy_samples(df: pd.DataFrame, 
                        return_column: str = 'forward_return',
                        noise_threshold: float = 0.004) -> pd.DataFrame:
    """
    Filter out noisy samples (returns close to zero).
    
    Args:
        df: Input DataFrame
        return_column: Column containing returns
        noise_threshold: Threshold for filtering noisy samples
        
    Returns:
        Filtered DataFrame
    """
    initial_rows = len(df)
    
    significant_mask = np.abs(df[return_column]) >= noise_threshold
    df_filtered = df[significant_mask].copy()
    
    removed_rows = initial_rows - len(df_filtered)
    if removed_rows > 0:
        print(f" Filtered out {removed_rows} noisy samples ({removed_rows/initial_rows:.1%})")
    
    return df_filtered

def get_final_feature_columns(df: pd.DataFrame) -> list:
    """
    Get the final list of feature columns for model training.
    
    Args:
        df: DataFrame with all features
        
    Returns:
        List of feature column names
    """
    exclude_columns = [
        'date', 'open', 'high', 'low', 'close', 'volume', 'symbol',
        'forward_return', 'target', 'target_strong', 'target_regression',
        'dividends', 'stock_splits'
    ]
    
    feature_columns = [col for col in df.columns 
                      if col not in exclude_columns and df[col].dtype in ['float64', 'int64']]
    
    return feature_columns

def build_features(symbol: str, 
                  data_dir: str = 'data/raw',
                  output_dir: str = 'data/processed',
                  save_features: bool = True) -> pd.DataFrame:
    """
    Build complete feature matrix for a stock symbol.
    
    Args:
        symbol: Stock symbol to process
        data_dir: Directory containing raw data
        output_dir: Directory to save processed features
        save_features: Whether to save the features to CSV
        
    Returns:
        DataFrame with complete feature matrix
    """
    print(f"\n Building features for {symbol}")
    logger.info("-")
    
    try:
        logger.info(" Loading data...")
        df = load_stock_data(symbol, data_dir)
        print(f"   Loaded {len(df)} records from {df['date'].min()} to {df['date'].max()}")
        
        logger.info(" Validating data...")
        df = validate_data(df, symbol)
        print(f"   Validated {len(df)} records")
        
        logger.info(" Calculating technical indicators...")
        df = calculate_all_core_indicators(df)
        core_features = len(get_feature_columns())
        print(f"   Added {core_features} core indicators")
        
        logger.info("🧹 Enhancing features...")
        df = clean_and_enhance_features(df)
        
        logger.info(" Creating target labels...")
        df = create_target_labels(df)
        
        logger.info(" Filtering noisy samples...")
        df = filter_noisy_samples(df)
        
        feature_columns = get_final_feature_columns(df)
        print(f" Final feature count: {len(feature_columns)}")
        
        nan_counts = df[feature_columns].isnull().sum()
        if nan_counts.sum() > 0:
            print(f"  Found NaN values in {(nan_counts > 0).sum()} features, filling with 0")
            df[feature_columns] = df[feature_columns].fillna(0)
        
        if save_features:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            feature_file = output_path / f"{symbol}_features.csv"
            df.to_csv(feature_file, index=False)
            print(f" Saved features to {feature_file}")
            
            feature_list_file = output_path / f"{symbol}_feature_list.txt"
            with open(feature_list_file, 'w') as f:
                for feature in feature_columns:
                    f.write(f"{feature}\n")
            print(f" Saved feature list to {feature_list_file}")
        
        logger.info("\n FEATURE SUMMARY")
        logger.info("-")
        print(f"Total samples: {len(df):,}")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"Features: {len(feature_columns)}")
        print(f"Target distribution: {df['target'].value_counts().to_dict()}")
        print(f"Target balance: {df['target'].mean():.1%} positive")
        
        return df
        
    except Exception as e:
        print(f" Error processing {symbol}: {str(e)}")
        raise

def build_features_for_multiple_stocks(symbols: list,
                                     data_dir: str = 'data/raw',
                                     output_dir: str = 'data/processed') -> dict:
    """
    Build features for multiple stocks.
    
    Args:
        symbols: List of stock symbols
        data_dir: Directory containing raw data
        output_dir: Directory to save processed features
        
    Returns:
        Dictionary with symbol as key and DataFrame as value
    """
    print(f" Building features for {len(symbols)} stocks")
    logger.info("=")
    
    results = {}
    failed_stocks = []
    
    for i, symbol in enumerate(symbols):
        print(f"\n[{i+1}/{len(symbols)}] Processing {symbol}...")
        
        try:
            df = build_features(symbol, data_dir, output_dir)
            results[symbol] = df
            print(f" Successfully processed {symbol}")
            
        except Exception as e:
            print(f" Failed to process {symbol}: {str(e)}")
            failed_stocks.append(symbol)
    
    # Summary
    logger.info("\n")
    logger.info(" FEATURE BUILDING SUMMARY")
    logger.info("=")
    print(f" Successfully processed: {len(results)} stocks")
    print(f" Failed to process: {len(failed_stocks)} stocks")
    
    if failed_stocks:
        print(f"Failed stocks: {', '.join(failed_stocks)}")
    
    return results

if __name__ == "__main__":
    test_symbol = "AAPL"
    print(f"🧪 Testing feature building with {test_symbol}")
    
    try:
        df = build_features(test_symbol)
        print(f"\n Test successful! Created {len(df)} samples with {len(get_final_feature_columns(df))} features")
        
        feature_cols = get_final_feature_columns(df)[:10]
        print(f"\nSample features: {feature_cols}")
        
    except Exception as e:
        print(f" Test failed: {str(e)}")
