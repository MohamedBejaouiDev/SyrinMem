#!/usr/bin/env python3
"""
Installation Validation Script
==============================

Validates the portfolio optimization system installation.
"""

import sys
import importlib
from pathlib import Path

def validate_system():
    """Validate system installation."""

    print("SYSTEM VALIDATION")
    print("=" * 30)

    # Check Python version
    print(f"Python version: {sys.version}")
    if sys.version_info < (3, 8):
        print("ERROR: Python 3.8+ required")
        return False

    # Check required packages
    required_packages = [
        'numpy', 'pandas', 'sklearn', 'matplotlib',
        'seaborn', 'plotly', 'cvxpy', 'yfinance', 'joblib'
    ]

    missing_packages = []
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"  OK: {package}")
        except ImportError:
            print(f"  MISSING: {package}")
            missing_packages.append(package)

    if missing_packages:
        print(f"Missing packages: {', '.join(missing_packages)}")
        return False

    # Check project structure
    required_dirs = ['src', 'data', 'models', 'outputs', 'configs']
    for dir_name in required_dirs:
        if Path(dir_name).exists():
            print(f"  OK: {dir_name}/ directory")
        else:
            print(f"  MISSING: {dir_name}/ directory")

    print("VALIDATION COMPLETE")
    return True

if __name__ == "__main__":
    success = validate_system()
    sys.exit(0 if success else 1)
