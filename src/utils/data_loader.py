import logging
logger = logging.getLogger(__name__)
"""
Data Loader Module
=================

This module provides a clean, efficient interface for loading stock data with:
- Caching for performance
- Consistent formatting across all stocks
- Sector metadata integration
- Batch loading capabilities
- Memory-efficient operations
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pickle
import hashlib
import os
from datetime import datetime
import sys

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.sector_mapping import get_stock_sector, get_stocks_by_sector, get_all_sectors, SECTOR_METADATA

class StockDataLoader:
    """
    Efficient stock data loader with caching and sector integration.
    """
    
    def __init__(self, 
                 raw_data_dir: str = 'data/raw',
                 processed_data_dir: str = 'data/processed',
                 cache_dir: str = 'data/cache',
                 use_cache: bool = True):
        """
        Initialize the data loader.
        
        Args:
            raw_data_dir: Directory containing raw CSV files
            processed_data_dir: Directory containing processed feature files
            cache_dir: Directory for caching loaded data
            use_cache: Whether to use caching for performance
        """
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.cache_dir = Path(cache_dir)
        self.use_cache = use_cache
        
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self._data_cache = {}
        self._metadata_cache = {}
    
    def _get_cache_key(self, symbol: str, data_type: str, **kwargs) -> str:
        """Generate cache key for a data request."""
        key_data = f"{symbol}_{data_type}_{str(sorted(kwargs.items()))}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load data from cache if available and valid."""
        if not self.use_cache:
            return None
            
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                return cached_data['data']
            except:
                cache_file.unlink(missing_ok=True)
        
        return None
    
    def _save_to_cache(self, cache_key: str, data: pd.DataFrame):
        """Save data to cache."""
        if not self.use_cache:
            return
            
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        
        try:
            cache_data = {
                'data': data,
                'timestamp': datetime.now(),
                'cache_key': cache_key
            }
            
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
        except Exception as e:
            print(f"  Warning: Could not save to cache: {e}")
    
    def load_raw_stock_data(self, symbol: str) -> pd.DataFrame:
        """
        Load raw stock data for a single symbol.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            DataFrame with raw OHLCV data
        """
        cache_key = self._get_cache_key(symbol, 'raw')
        
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        file_path = self.raw_data_dir / f"{symbol}.csv"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Raw data file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        
        df = self._standardize_raw_data(df, symbol)
        
        self._save_to_cache(cache_key, df)
        
        return df
    
    def load_processed_stock_data(self, symbol: str) -> pd.DataFrame:
        """
        Load processed feature data for a single symbol.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            DataFrame with processed features
        """
        cache_key = self._get_cache_key(symbol, 'processed')
        
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        file_path = self.processed_data_dir / f"{symbol}_features.csv"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Processed data file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        
        df = self._add_sector_metadata(df, symbol)
        
        self._save_to_cache(cache_key, df)
        
        return df
    
    def _standardize_raw_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Standardize raw data format."""
        result = df.copy()
        
        if 'date' in result.columns:
            result['date'] = pd.to_datetime(result['date'])
        
        column_mapping = {
            'Date': 'date',
            'Open': 'open',
            'High': 'high', 
            'Low': 'low',
            'Close': 'close',
            'Adj Close': 'adj_close',
            'Volume': 'volume'
        }
        
        for old_col, new_col in column_mapping.items():
            if old_col in result.columns:
                result = result.rename(columns={old_col: new_col})
        
        result['symbol'] = symbol
        
        if 'date' in result.columns:
            result = result.sort_values('date').reset_index(drop=True)
        
        return result
    
    def _add_sector_metadata(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Add sector metadata to the dataframe."""
        result = df.copy()
        
        sector = get_stock_sector(symbol)
        result['sector'] = sector
        
        sector_meta = SECTOR_METADATA.get(sector, {})
        result['sector_cyclical'] = sector_meta.get('cyclical', False)
        result['sector_defensive'] = sector_meta.get('defensive', False)
        
        return result
    
    def load_sector_data(self, sector: str, data_type: str = 'processed') -> Dict[str, pd.DataFrame]:
        """
        Load data for all stocks in a sector.
        
        Args:
            sector: Sector name (e.g., 'Technology')
            data_type: 'raw' or 'processed'
            
        Returns:
            Dictionary mapping stock symbols to DataFrames
        """
        stocks = get_stocks_by_sector(sector)
        
        if not stocks:
            raise ValueError(f"No stocks found for sector: {sector}")
        
        print(f" Loading {data_type} data for {len(stocks)} stocks in {sector} sector...")
        
        sector_data = {}
        failed_stocks = []
        
        for symbol in stocks:
            try:
                if data_type == 'raw':
                    df = self.load_raw_stock_data(symbol)
                else:
                    df = self.load_processed_stock_data(symbol)
                
                sector_data[symbol] = df
                
            except Exception as e:
                print(f"  Failed to load {symbol}: {e}")
                failed_stocks.append(symbol)
        
        if failed_stocks:
            print(f" Failed to load {len(failed_stocks)} stocks: {', '.join(failed_stocks)}")
        
        print(f" Successfully loaded {len(sector_data)} stocks for {sector}")
        
        return sector_data
    
    def load_all_sectors_data(self, data_type: str = 'processed') -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Load data for all sectors.
        
        Args:
            data_type: 'raw' or 'processed'
            
        Returns:
            Nested dictionary: {sector: {symbol: DataFrame}}
        """
        all_sectors = get_all_sectors()
        
        print(f" Loading {data_type} data for all {len(all_sectors)} sectors...")
        
        all_data = {}
        
        for sector in all_sectors:
            try:
                sector_data = self.load_sector_data(sector, data_type)
                all_data[sector] = sector_data
            except Exception as e:
                print(f" Failed to load sector {sector}: {e}")
        
        total_stocks = sum(len(stocks) for stocks in all_data.values())
        print(f" Loaded data for {total_stocks} stocks across {len(all_data)} sectors")
        
        return all_data
    
    def get_available_stocks(self, data_type: str = 'processed') -> List[str]:
        """Get list of available stock symbols."""
        if data_type == 'raw':
            data_dir = self.raw_data_dir
            pattern = "*.csv"
        else:
            data_dir = self.processed_data_dir
            pattern = "*_features.csv"
        
        files = list(data_dir.glob(pattern))
        
        if data_type == 'raw':
            stocks = [f.stem for f in files if f.name != 'all_stocks.csv']
        else:
            stocks = [f.stem.replace('_features', '') for f in files]
        
        return sorted(stocks)
    
    def get_data_summary(self) -> Dict:
        """Get summary of available data."""
        raw_stocks = self.get_available_stocks('raw')
        processed_stocks = self.get_available_stocks('processed')
        
        sector_counts = {}
        for sector in get_all_sectors():
            sector_stocks = get_stocks_by_sector(sector)
            available_processed = [s for s in sector_stocks if s in processed_stocks]
            sector_counts[sector] = {
                'total': len(sector_stocks),
                'processed': len(available_processed),
                'stocks': available_processed
            }
        
        return {
            'raw_stocks_count': len(raw_stocks),
            'processed_stocks_count': len(processed_stocks),
            'sectors_count': len(get_all_sectors()),
            'sector_breakdown': sector_counts,
            'cache_enabled': self.use_cache,
            'cache_dir': str(self.cache_dir)
        }
    
    def clear_cache(self):
        """Clear all cached data."""
        if self.cache_dir.exists():
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()
            print(f"  Cleared cache directory: {self.cache_dir}")
        
        self._data_cache.clear()
        self._metadata_cache.clear()

data_loader = StockDataLoader()

def load_stock_data(symbol: str, data_type: str = 'processed') -> pd.DataFrame:
    """Load data for a single stock."""
    if data_type == 'raw':
        return data_loader.load_raw_stock_data(symbol)
    else:
        return data_loader.load_processed_stock_data(symbol)

def load_sector_data(sector: str, data_type: str = 'processed') -> Dict[str, pd.DataFrame]:
    """Load data for all stocks in a sector."""
    return data_loader.load_sector_data(sector, data_type)

def get_data_summary() -> Dict:
    """Get summary of available data."""
    return data_loader.get_data_summary()

if __name__ == "__main__":
    logger.debug("🧪 Testing data loader...")
    
    try:
        df = load_stock_data('AAPL', 'processed')
        print(f" Loaded AAPL: {df.shape} with columns: {list(df.columns[:10])}...")
        print(f"   Sector: {df['sector'].iloc[0]}")
        print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    except Exception as e:
        print(f" Failed to load AAPL: {e}")
    
    try:
        tech_data = load_sector_data('Technology', 'processed')
        print(f" Loaded Technology sector: {len(tech_data)} stocks")
    except Exception as e:
        print(f" Failed to load Technology sector: {e}")
    
    summary = get_data_summary()
    print(f"\n Data Summary:")
    print(f"   Raw stocks: {summary['raw_stocks_count']}")
    print(f"   Processed stocks: {summary['processed_stocks_count']}")
    print(f"   Sectors: {summary['sectors_count']}")
    print(f"   Cache enabled: {summary['cache_enabled']}")
