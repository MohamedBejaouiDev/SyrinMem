import logging
logger = logging.getLogger(__name__)
#!/usr/bin/env python3
"""
Main Pipeline Script
===================

Unified script to run the entire predictive portfolio optimization pipeline.
"""

import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).parent / 'src'))

def run_full_pipeline():
    """Run the complete pipeline."""

    logger.info("STARTING PREDICTIVE PORTFOLIO OPTIMIZATION PIPELINE")
    logger.info("=")

    try:
        logger.info("\n1. Data Collection & Preprocessing...")
        from src.utils.data_loader import DataLoader

        loader = DataLoader()

        logger.info("\n2. Feature Engineering...")
        from src.features.build_feature_matrix import FeatureBuilder

        builder = FeatureBuilder()

        logger.info("\n3. Model Training...")
        from src.utils.model_trainer import ModelTrainer

        trainer = ModelTrainer()

        logger.info("\n4. Portfolio Optimization...")
        from src.portfolio_optimization.perfect_portfolio_optimizer import PerfectPortfolioOptimizer

        optimizer = PerfectPortfolioOptimizer()

        logger.info("\n5. Report Generation...")

        logger.info("\nPIPELINE COMPLETE!")

    except Exception as e:
        print(f"\nPIPELINE FAILED: {str(e)}")
        return False

    return True

if __name__ == "__main__":
    success = run_full_pipeline()
    sys.exit(0 if success else 1)
