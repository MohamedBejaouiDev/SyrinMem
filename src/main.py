"""
Stock Prediction Pipeline - Main Entry Point
============================================

This is the main entry point for the stock prediction project.
The pipeline follows these steps:

1. Data Collection (yfinance)
2. Feature Engineering (technical indicators)
3. Label Generation (binary classification)
4. Model Training (LogisticRegression, RandomForest, XGBoost)
5. Performance Analysis

Usage:
    python main.py --step collect --stocks AAPL,MSFT,GOOGL
    python main.py --step features --stocks AAPL
    python main.py --step train --stocks AAPL
    python main.py --step analyze
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def main():
    parser = argparse.ArgumentParser(description='Stock Prediction Pipeline')
    parser.add_argument('--step', choices=['collect', 'features', 'train', 'analyze'], 
                       required=True, help='Pipeline step to execute')
    parser.add_argument('--stocks', type=str, help='Comma-separated stock symbols')
    parser.add_argument('--start-date', type=str, default='2010-01-01', 
                       help='Start date for data collection')
    parser.add_argument('--end-date', type=str, default='2024-12-31',
                       help='End date for data collection')
    
    args = parser.parse_args()
    
    if args.step == 'collect':
        from utils.data_collector import collect_stock_data
        stocks = args.stocks.split(',') if args.stocks else ['AAPL', 'MSFT', 'GOOGL']
        collect_stock_data(stocks, args.start_date, args.end_date)
        
    elif args.step == 'features':
        from features.build_feature_matrix import build_features
        stocks = args.stocks.split(',') if args.stocks else ['AAPL']
        for stock in stocks:
            build_features(stock)
            
    elif args.step == 'train':
        from utils.model_trainer import train_models
        stocks = args.stocks.split(',') if args.stocks else ['AAPL']
        for stock in stocks:
            train_models(stock)
            
    elif args.step == 'analyze':
        from utils.performance_analyzer import analyze_performance
        analyze_performance()

if __name__ == "__main__":
    main()
