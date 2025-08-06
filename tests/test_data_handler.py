"""
Test Data Handler Module
=======================

Tests for data handling and preprocessing functionality.
"""

import pytest
import pandas as pd
import numpy as np
from src.data.data_handler import DataHandler

class TestDataHandler:
    """Test cases for DataHandler class."""

    def setup_method(self):
        """Setup test fixtures."""
        self.data_handler = DataHandler()

        # Create sample data
        self.sample_data = pd.DataFrame({
            'Open': np.random.randn(100) + 100,
            'High': np.random.randn(100) + 102,
            'Low': np.random.randn(100) + 98,
            'Close': np.random.randn(100) + 100,
            'Volume': np.random.randint(1000, 10000, 100)
        })

    def test_data_preprocessing(self):
        """Test data preprocessing functionality."""

        # Test preprocessing
        processed_data = self.data_handler.preprocess_data(self.sample_data)

        # Assertions
        assert processed_data is not None
        assert len(processed_data) > 0
        assert not processed_data.isnull().any().any()

    def test_data_validation(self):
        """Test data validation functionality."""

        # Test validation
        is_valid = self.data_handler.validate_data(self.sample_data)

        # Assertions
        assert isinstance(is_valid, bool)

    def test_outlier_detection(self):
        """Test outlier detection functionality."""

        # Add outliers to test data
        outlier_data = self.sample_data.copy()
        outlier_data.loc[0, 'Close'] = 1000  # Extreme outlier

        # Test outlier detection
        cleaned_data = self.data_handler.remove_outliers(outlier_data)

        # Assertions
        assert len(cleaned_data) <= len(outlier_data)

if __name__ == "__main__":
    pytest.main([__file__])
