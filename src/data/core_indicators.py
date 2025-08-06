import logging
logger = logging.getLogger(__name__)
"""
Core Technical Indicators Module
===============================

This module implements core technical indicators for stock prediction:
- MACD (Moving Average Convergence Divergence)
- RSI (Relative Strength Index)
- Bollinger Bands
- Moving Averages
- Momentum indicators
- Trend consistency measures

All indicators are designed to be robust and handle edge cases properly.
"""

import pandas as pd
import numpy as np
import ta
from typing import Tuple, Optional

def calculate_sma(data: pd.Series, window: int) -> pd.Series:
    """Calculate Simple Moving Average."""
    return data.rolling(window=window, min_periods=1).mean()

def calculate_ema(data: pd.Series, window: int) -> pd.Series:
    """Calculate Exponential Moving Average."""
    return data.ewm(span=window, adjust=False).mean()

def calculate_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Returns:
        Tuple of (macd_line, signal_line, histogram)
    """
    ema_fast = calculate_ema(close, fast)
    ema_slow = calculate_ema(close, slow)
    
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram

def calculate_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Relative Strength Index."""
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window, min_periods=1).mean()
    
    rs = gain / loss.replace(0, np.inf)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi.fillna(50)  # Fill NaN with neutral RSI value

def calculate_bollinger_bands(close: pd.Series, window: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate Bollinger Bands.
    
    Returns:
        Tuple of (upper_band, middle_band, lower_band)
    """
    middle_band = calculate_sma(close, window)
    std = close.rolling(window=window, min_periods=1).std()
    
    upper_band = middle_band + (std * std_dev)
    lower_band = middle_band - (std * std_dev)
    
    return upper_band, middle_band, lower_band

def calculate_momentum(close: pd.Series, window: int = 10) -> pd.Series:
    """Calculate price momentum."""
    return close.pct_change(periods=window)

def calculate_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """Calculate rolling volatility (standard deviation of returns)."""
    returns = close.pct_change()
    return returns.rolling(window=window, min_periods=1).std()

def calculate_trend_consistency(close: pd.Series, window: int = 20) -> pd.Series:
    """
    Calculate trend consistency - measures how consistently price moves in one direction.
    Returns values between 0 and 1, where 1 means perfect trend consistency.
    """
    returns = close.pct_change()
    
    # Count positive vs negative returns in rolling window
    positive_count = (returns > 0).rolling(window=window, min_periods=1).sum()
    total_count = returns.rolling(window=window, min_periods=1).count()
    
    # Calculate consistency as deviation from 50/50 split
    ratio = positive_count / total_count.replace(0, 1)
    consistency = 2 * np.abs(ratio - 0.5)  # 0 = no trend, 1 = perfect trend
    
    return consistency.fillna(0)

def calculate_price_position(close: pd.Series, high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
    """
    Calculate price position within recent range (0-1).
    0 = at recent low, 1 = at recent high.
    """
    rolling_high = high.rolling(window=window, min_periods=1).max()
    rolling_low = low.rolling(window=window, min_periods=1).min()
    
    range_size = rolling_high - rolling_low
    position = (close - rolling_low) / range_size.replace(0, 1)
    
    return position.clip(0, 1).fillna(0.5)

def calculate_volume_sma_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Calculate ratio of current volume to its moving average."""
    volume_sma = calculate_sma(volume, window)
    return (volume / volume_sma.replace(0, 1)).fillna(1)

def calculate_all_core_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all core technical indicators for a stock dataframe.
    
    Args:
        df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
        
    Returns:
        DataFrame with original data plus all technical indicators
    """
    result = df.copy()
    
    # Basic price data
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # Moving averages
    result['sma_10'] = calculate_sma(close, 10)
    result['sma_20'] = calculate_sma(close, 20)
    result['sma_50'] = calculate_sma(close, 50)
    result['ema_12'] = calculate_ema(close, 12)
    result['ema_26'] = calculate_ema(close, 26)
    
    # MACD
    macd_line, signal_line, histogram = calculate_macd(close)
    result['macd_line'] = macd_line
    result['macd_signal'] = signal_line
    result['macd_histogram'] = histogram
    
    # RSI
    result['rsi'] = calculate_rsi(close)
    
    # Bollinger Bands
    bb_upper, bb_middle, bb_lower = calculate_bollinger_bands(close)
    result['bb_upper'] = bb_upper
    result['bb_middle'] = bb_middle
    result['bb_lower'] = bb_lower
    result['bb_width'] = (bb_upper - bb_lower) / bb_middle
    result['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, 1)
    
    # Momentum and volatility
    result['momentum_5d'] = calculate_momentum(close, 5)
    result['momentum_10d'] = calculate_momentum(close, 10)
    result['momentum_20d'] = calculate_momentum(close, 20)
    result['volatility_20d'] = calculate_volatility(close, 20)
    
    # Trend and position indicators
    result['trend_consistency'] = calculate_trend_consistency(close, 20)
    result['price_position'] = calculate_price_position(close, high, low, 20)
    
    # Volume indicators
    result['volume_sma_ratio'] = calculate_volume_sma_ratio(volume, 20)
    
    # Price ratios
    result['close_to_sma20_ratio'] = close / result['sma_20']
    result['high_low_ratio'] = high / low.replace(0, 1)
    
    # Additional derived features
    result['rsi_oversold'] = (result['rsi'] < 30).astype(int)
    result['rsi_overbought'] = (result['rsi'] > 70).astype(int)
    result['macd_bullish'] = (result['macd_histogram'] > 0).astype(int)
    
    return result

def get_feature_columns() -> list:
    """Return list of all feature column names created by this module."""
    return [
        'sma_10', 'sma_20', 'sma_50', 'ema_12', 'ema_26',
        'macd_line', 'macd_signal', 'macd_histogram',
        'rsi', 'bb_upper', 'bb_middle', 'bb_lower', 'bb_width', 'bb_position',
        'momentum_5d', 'momentum_10d', 'momentum_20d', 'volatility_20d',
        'trend_consistency', 'price_position', 'volume_sma_ratio',
        'close_to_sma20_ratio', 'high_low_ratio',
        'rsi_oversold', 'rsi_overbought', 'macd_bullish'
    ]

if __name__ == "__main__":
    # Test with sample data
    logger.debug("Testing core indicators...")
    
    # Create sample data
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    np.random.seed(42)
    
    sample_data = pd.DataFrame({
        'date': dates,
        'open': 100 + np.cumsum(np.random.randn(100) * 0.5),
        'high': 100 + np.cumsum(np.random.randn(100) * 0.5) + 2,
        'low': 100 + np.cumsum(np.random.randn(100) * 0.5) - 2,
        'close': 100 + np.cumsum(np.random.randn(100) * 0.5),
        'volume': np.random.randint(1000000, 5000000, 100)
    })
    
    # Calculate indicators
    result = calculate_all_core_indicators(sample_data)
    
    print(f"Original columns: {len(sample_data.columns)}")
    print(f"With indicators: {len(result.columns)}")
    print(f"Feature columns: {len(get_feature_columns())}")
    logger.info("\nSample indicators:")
    print(result[['close', 'sma_20', 'rsi', 'macd_histogram', 'bb_position']].tail())
