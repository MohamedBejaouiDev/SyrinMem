import logging
logger = logging.getLogger(__name__)
"""
Sector Mapping Configuration
===========================

This module defines the GICS sector classification for all stocks in our dataset.
It provides utilities for grouping stocks by sector and accessing sector metadata.

GICS (Global Industry Classification Standard) Sectors:
- Technology
- Financials  
- Healthcare
- Consumer Discretionary
- Consumer Staples
- Energy
- Industrials
- Communication Services
"""

from typing import Dict, List, Set
import pandas as pd

# GICS Sector Mapping
SECTOR_MAPPING = {
    # Technology
    'AAPL': 'Technology',
    'MSFT': 'Technology', 
    'GOOGL': 'Technology',
    'NVDA': 'Technology',
    'META': 'Technology',
    
    # Financials
    'JPM': 'Financials',
    'BAC': 'Financials',
    'WFC': 'Financials',
    'GS': 'Financials',
    'MS': 'Financials',
    'C': 'Financials',
    
    # Healthcare
    'JNJ': 'Healthcare',
    'PFE': 'Healthcare',
    'UNH': 'Healthcare',
    'ABBV': 'Healthcare',
    'MRK': 'Healthcare',
    'TMO': 'Healthcare',
    
    # Consumer Discretionary
    'AMZN': 'Consumer Discretionary',
    'TSLA': 'Consumer Discretionary',
    
    # Consumer Staples
    'WMT': 'Consumer Staples',
    'PG': 'Consumer Staples',
    'KO': 'Consumer Staples',
    'PEP': 'Consumer Staples',
    'COST': 'Consumer Staples',
    
    # Energy
    'XOM': 'Energy',
    'CVX': 'Energy',
    'COP': 'Energy',
    'EOG': 'Energy',
    
    # Industrials
    'BA': 'Industrials',
    'CAT': 'Industrials',
    'GE': 'Industrials',
    'MMM': 'Industrials'
}

# Sector metadata with characteristics
SECTOR_METADATA = {
    'Technology': {
        'description': 'Software, hardware, semiconductors, and technology services',
        'characteristics': ['High growth', 'High volatility', 'Innovation-driven'],
        'typical_pe_range': (20, 40),
        'cyclical': False,
        'defensive': False
    },
    'Financials': {
        'description': 'Banks, insurance, investment services, and real estate',
        'characteristics': ['Interest rate sensitive', 'Economic cycle dependent', 'Regulatory impact'],
        'typical_pe_range': (10, 15),
        'cyclical': True,
        'defensive': False
    },
    'Healthcare': {
        'description': 'Pharmaceuticals, biotechnology, medical devices, and healthcare services',
        'characteristics': ['Defensive', 'Regulatory dependent', 'Long development cycles'],
        'typical_pe_range': (15, 25),
        'cyclical': False,
        'defensive': True
    },
    'Consumer Discretionary': {
        'description': 'Non-essential consumer goods and services',
        'characteristics': ['Economic sensitive', 'Consumer confidence dependent', 'Seasonal patterns'],
        'typical_pe_range': (15, 30),
        'cyclical': True,
        'defensive': False
    },
    'Consumer Staples': {
        'description': 'Essential consumer goods and services',
        'characteristics': ['Defensive', 'Stable demand', 'Dividend focused'],
        'typical_pe_range': (15, 25),
        'cyclical': False,
        'defensive': True
    },
    'Energy': {
        'description': 'Oil, gas, and renewable energy companies',
        'characteristics': ['Commodity dependent', 'High volatility', 'Geopolitical sensitive'],
        'typical_pe_range': (10, 20),
        'cyclical': True,
        'defensive': False
    },
    'Industrials': {
        'description': 'Manufacturing, transportation, and industrial services',
        'characteristics': ['Economic cycle dependent', 'Capital intensive', 'Global trade sensitive'],
        'typical_pe_range': (12, 20),
        'cyclical': True,
        'defensive': False
    }
}

def get_stock_sector(symbol: str) -> str:
    """
    Get the sector for a given stock symbol.
    
    Args:
        symbol: Stock symbol (e.g., 'AAPL')
        
    Returns:
        Sector name or 'Unknown' if not found
    """
    return SECTOR_MAPPING.get(symbol.upper(), 'Unknown')

def get_stocks_by_sector(sector: str) -> List[str]:
    """
    Get all stock symbols for a given sector.
    
    Args:
        sector: Sector name
        
    Returns:
        List of stock symbols in the sector
    """
    return [symbol for symbol, sec in SECTOR_MAPPING.items() if sec == sector]

def get_all_sectors() -> List[str]:
    """Get list of all unique sectors."""
    return list(set(SECTOR_MAPPING.values()))

def get_sector_groups() -> Dict[str, List[str]]:
    """
    Get dictionary mapping sectors to their stock symbols.
    
    Returns:
        Dictionary with sector names as keys and lists of symbols as values
    """
    sector_groups = {}
    for symbol, sector in SECTOR_MAPPING.items():
        if sector not in sector_groups:
            sector_groups[sector] = []
        sector_groups[sector].append(symbol)
    
    return sector_groups

def get_sector_metadata(sector: str) -> Dict:
    """
    Get metadata for a given sector.
    
    Args:
        sector: Sector name
        
    Returns:
        Dictionary with sector metadata
    """
    return SECTOR_METADATA.get(sector, {})

def validate_stock_coverage(available_stocks: List[str]) -> Dict:
    """
    Validate which stocks from our mapping are available in the dataset.
    
    Args:
        available_stocks: List of available stock symbols
        
    Returns:
        Dictionary with coverage statistics
    """
    available_set = set(stock.upper() for stock in available_stocks)
    mapped_set = set(SECTOR_MAPPING.keys())
    
    covered_stocks = mapped_set.intersection(available_set)
    missing_stocks = mapped_set - available_set
    unmapped_stocks = available_set - mapped_set
    
    # Count by sector
    sector_coverage = {}
    for sector in get_all_sectors():
        sector_stocks = set(get_stocks_by_sector(sector))
        covered_in_sector = sector_stocks.intersection(available_set)
        sector_coverage[sector] = {
            'total': len(sector_stocks),
            'covered': len(covered_in_sector),
            'coverage_pct': len(covered_in_sector) / len(sector_stocks) * 100,
            'stocks': list(covered_in_sector)
        }
    
    return {
        'total_mapped': len(mapped_set),
        'total_available': len(available_set),
        'covered_stocks': list(covered_stocks),
        'missing_stocks': list(missing_stocks),
        'unmapped_stocks': list(unmapped_stocks),
        'coverage_pct': len(covered_stocks) / len(mapped_set) * 100,
        'sector_coverage': sector_coverage
    }

def create_sector_summary_df() -> pd.DataFrame:
    """
    Create a summary DataFrame of all sectors and their stocks.
    
    Returns:
        DataFrame with sector information
    """
    data = []
    
    for sector in get_all_sectors():
        stocks = get_stocks_by_sector(sector)
        metadata = get_sector_metadata(sector)
        
        data.append({
            'sector': sector,
            'stock_count': len(stocks),
            'stocks': ', '.join(stocks),
            'description': metadata.get('description', ''),
            'cyclical': metadata.get('cyclical', False),
            'defensive': metadata.get('defensive', False),
            'characteristics': ', '.join(metadata.get('characteristics', []))
        })
    
    return pd.DataFrame(data)

def print_sector_summary():
    """Print a formatted summary of all sectors."""
    logger.info(" SECTOR MAPPING SUMMARY")
    logger.info("=")
    
    sector_groups = get_sector_groups()
    
    for sector, stocks in sector_groups.items():
        metadata = get_sector_metadata(sector)
        print(f"\n {sector} ({len(stocks)} stocks)")
        print(f"   Stocks: {', '.join(stocks)}")
        print(f"   Type: {'Cyclical' if metadata.get('cyclical') else 'Non-cyclical'}, "
              f"{'Defensive' if metadata.get('defensive') else 'Non-defensive'}")
        print(f"   Description: {metadata.get('description', 'N/A')}")
    
    print(f"\n Total: {len(SECTOR_MAPPING)} stocks across {len(get_all_sectors())} sectors")

if __name__ == "__main__":
    # Test the sector mapping
    logger.debug("🧪 Testing sector mapping...")
    
    # Print summary
    print_sector_summary()
    
    # Test individual functions
    print(f"\nTechnology stocks: {get_stocks_by_sector('Technology')}")
    print(f"AAPL sector: {get_stock_sector('AAPL')}")
    print(f"All sectors: {get_all_sectors()}")
    
    # Create summary DataFrame
    df = create_sector_summary_df()
    print(f"\nSector summary DataFrame shape: {df.shape}")
    print(df[['sector', 'stock_count', 'cyclical', 'defensive']].to_string(index=False))
