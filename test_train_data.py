"""
Tests for training data file validation.

This module contains tests to verify the integrity, structure, and quality
of the training data file (train.csv).
"""

import os
import pytest
import pandas as pd
from datetime import datetime


DATA_PATH = "./data/train.csv"


@pytest.fixture
def train_data():
    """Load training data for tests."""
    return pd.read_csv(DATA_PATH)


class TestTrainDataFileStructure:
    """Test suite for training data file structure and existence."""

    def test_file_exists(self):
        """Test that the training data file exists."""
        assert os.path.exists(DATA_PATH), f"Training data file not found at {DATA_PATH}"

    def test_file_not_empty(self):
        """Test that the training data file is not empty."""
        file_size = os.path.getsize(DATA_PATH)
        assert file_size > 0, "Training data file is empty"

    def test_file_readable(self):
        """Test that the training data file can be read as CSV."""
        try:
            df = pd.read_csv(DATA_PATH)
            assert df is not None
        except Exception as e:
            pytest.fail(f"Failed to read training data file: {e}")


class TestTrainDataColumns:
    """Test suite for training data columns and schema."""

    def test_has_required_columns(self, train_data):
        """Test that all required columns are present."""
        required_columns = ['date', 'store', 'item', 'sales']
        for col in required_columns:
            assert col in train_data.columns, f"Missing required column: {col}"

    def test_column_count(self, train_data):
        """Test that there are exactly 4 columns."""
        assert len(train_data.columns) == 4, \
            f"Expected 4 columns, found {len(train_data.columns)}"

    def test_column_order(self, train_data):
        """Test that columns are in the expected order."""
        expected_order = ['date', 'store', 'item', 'sales']
        assert list(train_data.columns) == expected_order, \
            f"Columns not in expected order. Got: {list(train_data.columns)}"


class TestTrainDataIntegrity:
    """Test suite for training data integrity and quality."""

    def test_no_missing_values(self, train_data):
        """Test that there are no missing values in any column."""
        missing_counts = train_data.isnull().sum()
        assert missing_counts.sum() == 0, \
            f"Found missing values:\n{missing_counts[missing_counts > 0]}"

    def test_no_duplicate_rows(self, train_data):
        """Test that there are no duplicate rows (same date, store, item)."""
        duplicate_count = train_data.duplicated(subset=['date', 'store', 'item']).sum()
        assert duplicate_count == 0, \
            f"Found {duplicate_count} duplicate rows"

    def test_data_not_empty(self, train_data):
        """Test that the dataset contains rows."""
        assert len(train_data) > 0, "Training data has no rows"

    def test_minimum_rows(self, train_data):
        """Test that dataset has a reasonable number of rows."""
        # With 10 stores, 50 items, and ~5 years of daily data
        # Expected: 10 * 50 * 365 * 5 = ~91,250 rows minimum
        min_expected_rows = 90000
        assert len(train_data) >= min_expected_rows, \
            f"Expected at least {min_expected_rows} rows, found {len(train_data)}"


class TestTrainDataTypes:
    """Test suite for data types and value ranges."""

    def test_date_format(self, train_data):
        """Test that dates are in valid format and can be parsed."""
        try:
            dates = pd.to_datetime(train_data['date'])
            assert dates.notna().all(), "Some dates could not be parsed"
        except Exception as e:
            pytest.fail(f"Date parsing failed: {e}")

    def test_date_range(self, train_data):
        """Test that dates fall within expected range."""
        dates = pd.to_datetime(train_data['date'])
        min_date = dates.min()
        max_date = dates.max()

        # Expected range: 2013-2017
        assert min_date.year >= 2013, f"Earliest date year is {min_date.year}, expected >= 2013"
        assert max_date.year <= 2018, f"Latest date year is {max_date.year}, expected <= 2018"

    def test_store_is_numeric(self, train_data):
        """Test that store column contains numeric values."""
        assert pd.api.types.is_numeric_dtype(train_data['store']), \
            "Store column should be numeric"

    def test_item_is_numeric(self, train_data):
        """Test that item column contains numeric values."""
        assert pd.api.types.is_numeric_dtype(train_data['item']), \
            "Item column should be numeric"

    def test_sales_is_numeric(self, train_data):
        """Test that sales column contains numeric values."""
        assert pd.api.types.is_numeric_dtype(train_data['sales']), \
            "Sales column should be numeric"

    def test_store_range(self, train_data):
        """Test that store IDs are within valid range."""
        assert train_data['store'].min() >= 1, "Store ID should be at least 1"
        assert train_data['store'].max() <= 10, "Store ID should be at most 10"

    def test_item_range(self, train_data):
        """Test that item IDs are within valid range."""
        assert train_data['item'].min() >= 1, "Item ID should be at least 1"
        assert train_data['item'].max() <= 50, "Item ID should be at most 50"

    def test_sales_positive(self, train_data):
        """Test that sales values are non-negative."""
        assert (train_data['sales'] >= 0).all(), \
            f"Found negative sales values. Min: {train_data['sales'].min()}"

    def test_sales_reasonable_range(self, train_data):
        """Test that sales values are within reasonable range."""
        # Sales should be realistic (not millions of items per day)
        max_reasonable_sales = 10000
        assert train_data['sales'].max() <= max_reasonable_sales, \
            f"Found unusually high sales value: {train_data['sales'].max()}"


class TestTrainDataConsistency:
    """Test suite for data consistency and business logic."""

    def test_all_stores_present(self, train_data):
        """Test that all stores (1-10) have data."""
        unique_stores = train_data['store'].unique()
        expected_stores = set(range(1, 11))
        actual_stores = set(unique_stores)

        assert actual_stores == expected_stores, \
            f"Missing stores: {expected_stores - actual_stores}"

    def test_all_items_present(self, train_data):
        """Test that all items (1-50) have data."""
        unique_items = train_data['item'].unique()
        expected_items = set(range(1, 51))
        actual_items = set(unique_items)

        assert actual_items == expected_items, \
            f"Missing items: {expected_items - actual_items}"

    def test_continuous_date_range(self, train_data):
        """Test that there are no gaps in the date range for each store-item combo."""
        dates = pd.to_datetime(train_data['date'])
        min_date = dates.min()
        max_date = dates.max()

        # Calculate expected number of days
        expected_days = (max_date - min_date).days + 1

        # For each store-item combination, check date continuity
        for (store, item), group in train_data.groupby(['store', 'item']):
            group_dates = pd.to_datetime(group['date']).sort_values()
            assert len(group_dates) == expected_days, \
                f"Store {store}, Item {item} has {len(group_dates)} days, expected {expected_days}"

    def test_sales_statistics(self, train_data):
        """Test that sales statistics are reasonable."""
        sales_mean = train_data['sales'].mean()
        sales_std = train_data['sales'].std()

        # Mean sales should be positive and reasonable
        assert sales_mean > 0, "Mean sales should be positive"
        assert sales_mean < 1000, f"Mean sales seems too high: {sales_mean}"

        # Standard deviation should be positive
        assert sales_std > 0, "Sales standard deviation should be positive"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
