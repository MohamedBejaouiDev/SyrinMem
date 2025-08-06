import logging
logger = logging.getLogger(__name__)
#!/usr/bin/env python3
"""
Setup Script
============

Script to set up the environment and validate installation.
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages."""

    logger.info("Installing requirements...")

    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        logger.info("Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to install requirements: {e}")
        return False

def validate_installation():
    """Validate that key packages are installed."""

    logger.info("Validating installation...")

    required_packages = [
        'numpy', 'pandas', 'sklearn', 'xgboost', 'cvxpy',
        'matplotlib', 'seaborn', 'plotly', 'joblib', 'scipy'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
            print(f"   OK: {package}")
        except ImportError:
            print(f"   MISSING: {package}")
            missing_packages.append(package)

    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        return False
    else:
        logger.info("\nAll packages validated")
        return True

def main():
    """Main setup function."""

    logger.info("PORTFOLIO OPTIMIZATION SYSTEM SETUP")
    logger.info("=")

    # Install requirements
    if not install_requirements():
        return False

    # Validate installation
    if not validate_installation():
        return False

    logger.info("\nSETUP COMPLETE!")
    logger.info("You can now run the pipeline with: python run_pipeline.py")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
