# Training Data Test Suite

This test suite validates the integrity and quality of the training data file (`./data/train.csv`) for the store-item demand forecasting project.

## Setup

1. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running Tests

### Run all tests:
```bash
pytest test_train_data.py -v
```

### Run specific test class:
```bash
pytest test_train_data.py::TestTrainDataIntegrity -v
```

### Run a specific test:
```bash
pytest test_train_data.py::TestTrainDataIntegrity::test_no_missing_values -v
```

### Run with more detailed output:
```bash
pytest test_train_data.py -v -s
```

## Test Coverage

### 1. File Structure Tests (3 tests)
- `test_file_exists` - Verifies file exists at expected path
- `test_file_not_empty` - Confirms file contains data
- `test_file_readable` - Validates file can be read as CSV

### 2. Column Tests (3 tests)
- `test_has_required_columns` - Ensures all required columns present (date, store, item, sales)
- `test_column_count` - Validates exactly 4 columns exist
- `test_column_order` - Checks columns are in correct order

### 3. Data Integrity Tests (4 tests)
- `test_no_missing_values` - No null/missing values in any column
- `test_no_duplicate_rows` - No duplicate date-store-item combinations
- `test_data_not_empty` - Dataset contains at least one row
- `test_minimum_rows` - Dataset has expected number of rows (~913K)

### 4. Data Type Tests (9 tests)
- `test_date_format` - Dates are parseable
- `test_date_range` - Dates fall within 2013-2018 range
- `test_store_is_numeric` - Store IDs are numeric
- `test_item_is_numeric` - Item IDs are numeric
- `test_sales_is_numeric` - Sales values are numeric
- `test_store_range` - Store IDs are 1-10
- `test_item_range` - Item IDs are 1-50
- `test_sales_positive` - Sales values are non-negative
- `test_sales_reasonable_range` - Sales values are within reasonable bounds

### 5. Consistency Tests (4 tests)
- `test_all_stores_present` - All 10 stores have data
- `test_all_items_present` - All 50 items have data
- `test_continuous_date_range` - No gaps in dates for each store-item combo
- `test_sales_statistics` - Sales statistics are reasonable

## Expected Data Characteristics

- **Stores**: 10 (IDs 1-10)
- **Items**: 50 (IDs 1-50)
- **Date Range**: 2013-01-01 to 2017-12-31
- **Total Rows**: ~913,000 (10 stores × 50 items × 1,826 days)
- **Columns**: date, store, item, sales

## Test Results

```
============================= test session starts ==============================
23 passed in 2.47s
```

All tests passing indicates the training data is:
- ✅ Complete (no missing values)
- ✅ Consistent (no duplicates, all stores/items present)
- ✅ Valid (correct data types and ranges)
- ✅ Continuous (no date gaps)
