import logging
logger = logging.getLogger(__name__)
"""
Clean Features Module
====================

This module handles feature cleaning, smoothing, and additional derived features.
It focuses on creating robust, normalized features that work well with machine learning models.
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler

def smooth_features(df: pd.DataFrame, columns: List[str], window: int = 3) -> pd.DataFrame:
    """
    Apply smoothing to specified columns to reduce noise.
    
    Args:
        df: Input DataFrame
        columns: List of column names to smooth
        window: Rolling window size for smoothing
        
    Returns:
        DataFrame with smoothed features
    """
    result = df.copy()
    
    for col in columns:
        if col in df.columns:
            result[f'{col}_smooth'] = df[col].rolling(window=window, min_periods=1, center=True).mean()
    
    return result

def create_lag_features(df: pd.DataFrame, columns: List[str], lags: List[int] = [1, 2, 3, 5]) -> pd.DataFrame:
    """
    Create lagged versions of features.
    
    Args:
        df: Input DataFrame
        columns: List of column names to create lags for
        lags: List of lag periods
        
    Returns:
        DataFrame with lag features
    """
    result = df.copy()
    
    for col in columns:
        if col in df.columns:
            for lag in lags:
                result[f'{col}_lag_{lag}'] = df[col].shift(lag)
    
    return result

def create_rolling_features(df: pd.DataFrame, columns: List[str], windows: List[int] = [5, 10, 20]) -> pd.DataFrame:
    """
    Create rolling statistics for features.
    
    Args:
        df: Input DataFrame
        columns: List of column names to create rolling features for
        windows: List of window sizes
        
    Returns:
        DataFrame with rolling features
    """
    result = df.copy()
    
    for col in columns:
        if col in df.columns:
            for window in windows:
                result[f'{col}_mean_{window}'] = df[col].rolling(window=window, min_periods=1).mean()
                
                result[f'{col}_std_{window}'] = df[col].rolling(window=window, min_periods=1).std().fillna(0)
                
                result[f'{col}_min_{window}'] = df[col].rolling(window=window, min_periods=1).min()
                result[f'{col}_max_{window}'] = df[col].rolling(window=window, min_periods=1).max()
    
    return result

def create_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create ratio-based features that are often predictive.
    
    Args:
        df: Input DataFrame with price and volume data
        
    Returns:
        DataFrame with ratio features
    """
    result = df.copy()
    
    if all(col in df.columns for col in ['high', 'low', 'close', 'open']):
        result['high_low_spread'] = (df['high'] - df['low']) / df['close']
        result['open_close_spread'] = (df['close'] - df['open']) / df['open'].replace(0, 1)
        result['intraday_return'] = (df['close'] - df['open']) / df['open'].replace(0, 1)
    
    if 'volume' in df.columns:
        result['volume_change'] = df['volume'].pct_change().fillna(0)
        
        if 'close' in df.columns:
            price_change = df['close'].pct_change().fillna(0)
            correlation_values = []
            for i in range(len(df)):
                start_idx = max(0, i - 19)  # 20-day window
                end_idx = i + 1

                if end_idx - start_idx >= 2:  # Need at least 2 points for correlation
                    price_slice = price_change.iloc[start_idx:end_idx]
                    volume_slice = result['volume_change'].iloc[start_idx:end_idx]

                    if price_slice.std() > 0 and volume_slice.std() > 0:
                        corr = price_slice.corr(volume_slice)
                        correlation_values.append(corr if not pd.isna(corr) else 0)
                    else:
                        correlation_values.append(0)
                else:
                    correlation_values.append(0)

            result['volume_price_correlation'] = correlation_values
    
    return result

def create_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create advanced momentum features.
    
    Args:
        df: Input DataFrame with price data
        
    Returns:
        DataFrame with momentum features
    """
    result = df.copy()
    
    if 'close' in df.columns:
        close = df['close']
        
        for period in [3, 7, 14, 21, 30]:
            result[f'momentum_{period}d'] = close.pct_change(periods=period)
        
        result['momentum_acceleration'] = result['momentum_10d'].diff()
        
        result['momentum_strength'] = np.abs(result['momentum_10d'])
        
        result['momentum_consistency'] = (
            (result['momentum_5d'] > 0).rolling(window=20, min_periods=1).mean()
        )
    
    return result

def create_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create volatility-based features.
    
    Args:
        df: Input DataFrame with price data
        
    Returns:
        DataFrame with volatility features
    """
    result = df.copy()
    
    if 'close' in df.columns:
        returns = df['close'].pct_change().fillna(0)
        
        for window in [5, 10, 20, 30]:
            result[f'volatility_{window}d'] = returns.rolling(window=window, min_periods=1).std()
        
        result['volatility_ratio_short_long'] = (
            result['volatility_5d'] / result['volatility_20d'].replace(0, 1)
        )
        
        result['volatility_trend'] = result['volatility_20d'].pct_change(periods=5).fillna(0)
        
        if all(col in df.columns for col in ['high', 'low']):
            result['hl_volatility'] = (
                np.log(df['high'] / df['low'].replace(0, 1))
                .rolling(window=20, min_periods=1).mean()
            )
    
    return result

def normalize_features(df: pd.DataFrame, feature_columns: List[str], 
                      method: str = 'robust') -> pd.DataFrame:
    """
    Normalize features using specified method.
    
    Args:
        df: Input DataFrame
        feature_columns: List of columns to normalize
        method: 'standard', 'robust', or 'minmax'
        
    Returns:
        DataFrame with normalized features
    """
    result = df.copy()
    
    existing_columns = [col for col in feature_columns if col in df.columns]
    
    if not existing_columns:
        return result
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:  # minmax
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
    
    scaled_data = scaler.fit_transform(df[existing_columns].fillna(0))
    
    for i, col in enumerate(existing_columns):
        result[f'{col}_norm'] = scaled_data[:, i]
    
    return result

def clean_and_enhance_features(df: pd.DataFrame, 
                              smooth_columns: Optional[List[str]] = None,
                              create_lags: bool = True,
                              create_rolling: bool = True,
                              normalize: bool = True) -> pd.DataFrame:
    """
    Apply all feature cleaning and enhancement steps.
    
    Args:
        df: Input DataFrame
        smooth_columns: Columns to smooth (if None, auto-select)
        create_lags: Whether to create lag features
        create_rolling: Whether to create rolling features
        normalize: Whether to normalize features
        
    Returns:
        DataFrame with cleaned and enhanced features
    """
    result = df.copy()
    
    logger.info("🧹 Cleaning and enhancing features...")
    
    result = create_ratio_features(result)
    
    result = create_momentum_features(result)
    
    result = create_volatility_features(result)
    
    if smooth_columns is None:
        smooth_columns = [col for col in result.columns 
                         if any(indicator in col.lower() 
                               for indicator in ['rsi', 'macd', 'momentum', 'volatility'])]
    
    if smooth_columns:
        result = smooth_features(result, smooth_columns, window=3)
    
    if create_lags:
        lag_columns = ['close', 'volume', 'rsi', 'macd_histogram']
        lag_columns = [col for col in lag_columns if col in result.columns]
        if lag_columns:
            result = create_lag_features(result, lag_columns, lags=[1, 2, 3])
    
    if create_rolling:
        rolling_columns = ['volume_change', 'momentum_strength']
        rolling_columns = [col for col in rolling_columns if col in result.columns]
        if rolling_columns:
            result = create_rolling_features(result, rolling_columns, windows=[5, 10])
    
    if normalize:
        exclude_columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'symbol']
        feature_columns = [col for col in result.columns 
                          if col not in exclude_columns and result[col].dtype in ['float64', 'int64']]
        
        if feature_columns:
            result = normalize_features(result, feature_columns, method='robust')
    
    print(f" Feature enhancement complete. Added {len(result.columns) - len(df.columns)} new features.")
    
    return result

if __name__ == "__main__":
    logger.debug("Testing feature cleaning and enhancement...")
    
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    np.random.seed(42)
    
    sample_data = pd.DataFrame({
        'date': dates,
        'open': 100 + np.cumsum(np.random.randn(50) * 0.5),
        'high': 100 + np.cumsum(np.random.randn(50) * 0.5) + 2,
        'low': 100 + np.cumsum(np.random.randn(50) * 0.5) - 2,
        'close': 100 + np.cumsum(np.random.randn(50) * 0.5),
        'volume': np.random.randint(1000000, 5000000, 50),
        'rsi': np.random.uniform(20, 80, 50),
        'macd_histogram': np.random.randn(50) * 0.1
    })
    
    enhanced_data = clean_and_enhance_features(sample_data)
    
    print(f"Original columns: {len(sample_data.columns)}")
    print(f"Enhanced columns: {len(enhanced_data.columns)}")
    print(f"Added {len(enhanced_data.columns) - len(sample_data.columns)} new features")
    
    new_columns = [col for col in enhanced_data.columns if col not in sample_data.columns]
    print(f"\nSample new features: {new_columns[:10]}")
