import logging
logger = logging.getLogger(__name__)
"""
Data Collection Module for Stock Prediction Pipeline
===================================================

This module handles downloading historical stock data using yfinance.
It collects 10+ years of daily OHLCV data for multiple stocks across different sectors.

Usage:
    from utils.data_collector import collect_stock_data
    collect_stock_data(['AAPL', 'MSFT', 'GOOGL'], '2010-01-01', '2024-12-31')
"""

import yfinance as yf
import pandas as pd
import os
from pathlib import Path
from tqdm import tqdm
import time

def get_default_stocks():
    """
    Returns a diversified list of stocks across different sectors.
    
    Returns:
        dict: Dictionary with sector names as keys and stock symbols as values
    """
    return {
        'Technology': ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'META', 'TSLA'],
        'Finance': ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C'],
        'Healthcare': ['JNJ', 'PFE', 'UNH', 'ABBV', 'MRK', 'TMO'],
        'Consumer': ['AMZN', 'WMT', 'PG', 'KO', 'PEP', 'COST'],
        'Energy': ['XOM', 'CVX', 'COP', 'EOG'],
        'Industrial': ['BA', 'CAT', 'GE', 'MMM']
    }

def download_stock_data(symbol, start_date, end_date, max_retries=3):
    """
    Download stock data for a single symbol with retry logic.
    
    Args:
        symbol (str): Stock symbol (e.g., 'AAPL')
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        max_retries (int): Maximum number of retry attempts
        
    Returns:
        pd.DataFrame: Stock data with OHLCV columns, or None if failed
    """
    for attempt in range(max_retries):
        try:
            print(f"  Downloading {symbol} (attempt {attempt + 1}/{max_retries})...")
            
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=start_date, end=end_date)
            
            if data.empty:
                print(f"    No data found for {symbol}")
                return None
                
            data.reset_index(inplace=True)

            data.columns = [col.replace(' ', '_').lower() for col in data.columns]

            data['symbol'] = symbol

            data['date'] = pd.to_datetime(data['date'])
            
            print(f"   Successfully downloaded {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            print(f"   Error downloading {symbol} (attempt {attempt + 1}): {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(2)  # Wait before retry
            
    print(f"   Failed to download {symbol} after {max_retries} attempts")
    return None

def collect_stock_data(symbols=None, start_date='2010-01-01', end_date='2024-12-31', 
                      save_individual=True, save_combined=True):
    """
    Collect historical stock data for multiple symbols.
    
    Args:
        symbols (list): List of stock symbols. If None, uses default diversified list
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        save_individual (bool): Whether to save individual CSV files per stock
        save_combined (bool): Whether to save a combined CSV file
        
    Returns:
        dict: Dictionary with symbol as key and DataFrame as value
    """
    if symbols is None:
        default_stocks = get_default_stocks()
        symbols = []
        for sector, stocks in default_stocks.items():
            symbols.extend(stocks)
        print(f"Using default stock list: {len(symbols)} stocks across {len(default_stocks)} sectors")
    
    output_dir = Path('data/raw')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n Starting data collection for {len(symbols)} stocks")
    print(f" Date range: {start_date} to {end_date}")
    print(f" Output directory: {output_dir}")
    logger.info("-")
    
    collected_data = {}
    failed_symbols = []
    
    for i, symbol in enumerate(tqdm(symbols, desc="Downloading stocks")):
        print(f"\n[{i+1}/{len(symbols)}] Processing {symbol}...")
        
        data = download_stock_data(symbol, start_date, end_date)
        
        if data is not None:
            collected_data[symbol] = data
            
            if save_individual:
                filename = output_dir / f"{symbol}.csv"
                data.to_csv(filename, index=False)
                print(f"   Saved to {filename}")
        else:
            failed_symbols.append(symbol)
    
    if save_combined and collected_data:
        print(f"\n Creating combined dataset...")
        combined_data = pd.concat(collected_data.values(), ignore_index=True)
        combined_filename = output_dir / "all_stocks.csv"
        combined_data.to_csv(combined_filename, index=False)
        print(f" Combined data saved to {combined_filename}")
        print(f" Total records: {len(combined_data):,}")
    
    logger.info("\n")
    logger.info(" DATA COLLECTION SUMMARY")
    logger.info("=")
    print(f" Successfully collected: {len(collected_data)} stocks")
    print(f" Failed to collect: {len(failed_symbols)} stocks")
    
    if failed_symbols:
        print(f"Failed symbols: {', '.join(failed_symbols)}")
    
    if collected_data:
        total_records = sum(len(df) for df in collected_data.values())
        print(f" Total records collected: {total_records:,}")
        
        all_dates = []
        for df in collected_data.values():
            all_dates.extend(df['date'].tolist())
        
        if all_dates:
            min_date = min(all_dates).strftime('%Y-%m-%d')
            max_date = max(all_dates).strftime('%Y-%m-%d')
            print(f" Actual date range: {min_date} to {max_date}")
    
    return collected_data

if __name__ == "__main__":
    logger.info(" Stock Data Collector")
    logger.info("=")
    
    test_symbols = ['AAPL', 'MSFT', 'GOOGL']
    data = collect_stock_data(test_symbols, '2020-01-01', '2024-12-31')
    
    print(f"\n Collection complete! Collected data for {len(data)} stocks.")
