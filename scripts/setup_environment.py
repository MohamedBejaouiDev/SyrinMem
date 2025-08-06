#!/usr/bin/env python3
"""
Environment Setup Script
========================

Sets up the portfolio optimization system environment.
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages."""

    print("Installing requirements...")

    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to install requirements: {e}")
        return False

def validate_installation():
    """Validate installation."""

    print("Validating installation...")

    required_packages = [
        'numpy', 'pandas', 'scikit-learn', 'matplotlib',
        'seaborn', 'plotly', 'cvxpy', 'yfinance'
    ]

    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"  OK: {package}")
        except ImportError:
            print(f"  MISSING: {package}")
            missing.append(package)

    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        return False
    else:
        print("All packages validated")
        return True

def main():
    """Main setup function."""

    print("PORTFOLIO OPTIMIZATION SYSTEM SETUP")
    print("=" * 50)

    if not install_requirements():
        return False

    if not validate_installation():
        return False

    print("SETUP COMPLETE!")
    print("You can now run: python main.py --pipeline full")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
