# Sales Forecasting Model

A robust time series forecasting model for predicting store-item sales using LightGBM with engineered features.

## Overview

This model predicts daily sales for store-item combinations using historical sales data. It employs advanced feature engineering techniques including lag features, rolling statistics, and temporal patterns.

## Features

### Model Architecture
- **Algorithm**: LightGBM Gradient Boosting
- **Type**: Regression
- **Input**: Date, Store ID, Item ID
- **Output**: Predicted Sales

### Feature Engineering
The model creates 47+ features from the raw data:

1. **Temporal Features**
   - Year, month, day, day of week
   - Day of year, week of year, quarter
   - Is weekend, is month start/end

2. **Lag Features** (Previous sales)
   - 1, 2, 3, 7, 14, 28, 30, 60, 90 days

3. **Rolling Statistics** (7, 14, 30, 60, 90 day windows)
   - Mean, standard deviation
   - Min, max values

4. **Expanding Statistics**
   - Cumulative mean and std

5. **Aggregated Features**
   - Monthly statistics per store-item

## Model Performance

### Validation Results
- **RMSE**: 7.29 (validation set)
- **MAE**: 5.67 (validation set)
- **Validation Split**: 15% (time-based)

### Top Important Features
1. Monthly mean sales
2. Monthly std
3. Day of month
4. Day of week
5. 7-day lag
6. 14-day lag
7. 30-day rolling std

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python 3.8+
- pandas >= 2.0.0
- numpy >= 1.24.0
- lightgbm >= 4.0.0
- scikit-learn >= 1.3.0
- joblib >= 1.3.0

## Usage

### 1. Train the Model

```bash
# Train on training data
python sales_forecasting_model.py
```

This will:
- Load `./data/train.csv`
- Create features
- Train LightGBM model
- Save model to `sales_forecasting_model.pkl`

### 2. Make Predictions

#### Standard Prediction (Test File)
```bash
python predict.py \
  --test ./data/test.csv \
  --train ./data/train.csv \
  --model sales_forecasting_model.pkl \
  --output submission.csv
```

#### Custom Date Range Prediction
```bash
python predict.py \
  --store 1 \
  --item 5 \
  --start-date 2018-01-01 \
  --end-date 2018-01-31 \
  --train ./data/train.csv \
  --model sales_forecasting_model.pkl
```

### 3. Programmatic Usage

```python
from sales_forecasting_model import SalesForecastingModel
import pandas as pd

# Load and train
model = SalesForecastingModel()
train_df = pd.read_csv('./data/train.csv')
model.train(train_df)
model.save('my_model.pkl')

# Make predictions
test_df = pd.read_csv('./data/test.csv')
predictions = model.predict(test_df, historical_df=train_df)

# Save results
test_df['sales'] = predictions
test_df.to_csv('predictions.csv', index=False)
```

## Data Format

### Training Data
CSV with columns:
- `date`: Date in YYYY-MM-DD format
- `store`: Store ID (integer)
- `item`: Item ID (integer)
- `sales`: Sales quantity (numeric)

Example:
```csv
date,store,item,sales
2013-01-01,1,1,13
2013-01-02,1,1,11
2013-01-03,1,1,14
```

### Test Data
CSV with columns:
- `id`: Row identifier (optional)
- `date`: Date in YYYY-MM-DD format
- `store`: Store ID (integer)
- `item`: Item ID (integer)

### Prediction Output
CSV with columns:
- `id`: Row identifier (if present in input)
- `sales`: Predicted sales

## Model Details

### Training Process
1. **Feature Creation**: Generates lag features and rolling statistics
2. **Data Splitting**: 85% train, 15% validation (chronological)
3. **Training**: 1000 boosting rounds with early stopping
4. **Validation**: Time-based validation on most recent data

### Hyperparameters
```python
{
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'max_depth': -1,
    'min_child_samples': 20,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1
}
```

## Project Structure

```
.
├── data/
│   ├── train.csv           # Training data
│   ├── test.csv            # Test data
│   └── sample_submission.csv
├── sales_forecasting_model.py  # Model class
├── predict.py              # Prediction script
├── test_train_data.py      # Data validation tests
├── requirements.txt        # Dependencies
├── MODEL_README.md         # This file
└── sales_forecasting_model.pkl  # Trained model
```

## Advanced Usage

### Custom Model Training

```python
from sales_forecasting_model import SalesForecastingModel

# Initialize model
model = SalesForecastingModel()

# Custom hyperparameters
custom_params = {
    'objective': 'regression',
    'learning_rate': 0.03,
    'num_leaves': 50,
    'max_depth': 10
}

# Train with custom params
history = model.train(
    train_df,
    validation_split=0.2,
    params=custom_params
)

# Access training history
print(f"Validation RMSE: {history['val_rmse']}")
print(history['feature_importance'].head(10))
```

### Batch Predictions

```python
# Predict for multiple store-item combinations
import pandas as pd
from datetime import datetime, timedelta

# Create test data
dates = pd.date_range('2018-01-01', '2018-03-31')
stores = range(1, 11)
items = range(1, 51)

test_data = []
for store in stores:
    for item in items:
        for date in dates:
            test_data.append({
                'date': date,
                'store': store,
                'item': item
            })

test_df = pd.DataFrame(test_data)

# Predict
predictions = model.predict(test_df, historical_df=train_df)
test_df['predicted_sales'] = predictions
```

## Performance Tips

1. **Memory**: Model uses ~2GB RAM during training
2. **Speed**: Training takes ~2-3 minutes on modern hardware
3. **Prediction**: ~45,000 predictions in < 10 seconds

## Limitations

1. Requires historical data for lag features
2. Best for short-term forecasts (1-90 days)
3. Assumes stationary patterns (no major trend changes)
4. Needs at least 90 days of history for optimal performance

## Future Improvements

- [ ] Add external features (holidays, promotions)
- [ ] Implement ensemble methods
- [ ] Add uncertainty quantification
- [ ] Support for seasonal decomposition
- [ ] Multi-step ahead forecasting
- [ ] Automated hyperparameter tuning

## Troubleshooting

### Issue: NaN predictions
**Solution**: Ensure historical data is provided and covers at least 90 days

### Issue: Poor accuracy for new items
**Solution**: New items without history will use aggregate statistics; collect more data

### Issue: Memory errors
**Solution**: Process predictions in batches or increase system RAM

## License

This model is provided as-is for forecasting store-item sales.

## Contact

For questions or issues, refer to the project documentation.
