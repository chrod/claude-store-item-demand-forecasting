"""
Example Usage of Sales Forecasting Model

This script demonstrates various ways to use the sales forecasting model.
"""

import pandas as pd
import numpy as np
from sales_forecasting_model import SalesForecastingModel
from datetime import datetime, timedelta


def example_1_basic_prediction():
    """Example 1: Basic prediction on test data"""
    print("=" * 70)
    print("EXAMPLE 1: Basic Prediction on Test Data")
    print("=" * 70)

    # Load data
    train_df = pd.read_csv('./data/train.csv')
    test_df = pd.read_csv('./data/test.csv')

    # Load trained model
    model = SalesForecastingModel()
    model.load('sales_forecasting_model.pkl')

    # Make predictions
    predictions = model.predict(test_df, historical_df=train_df)

    # Display results
    result = test_df.copy()
    result['predicted_sales'] = predictions

    print(f"\nPredictions for first 10 rows:")
    print(result.head(10).to_string(index=False))

    print(f"\nSummary Statistics:")
    print(f"  Total Predictions: {len(predictions)}")
    print(f"  Average Sales:     {predictions.mean():.2f}")
    print(f"  Min Sales:         {predictions.min():.2f}")
    print(f"  Max Sales:         {predictions.max():.2f}")
    print()


def example_2_specific_store_item():
    """Example 2: Predict for a specific store-item combination"""
    print("=" * 70)
    print("EXAMPLE 2: Predict for Specific Store-Item Combination")
    print("=" * 70)

    # Load model and data
    model = SalesForecastingModel()
    model.load('sales_forecasting_model.pkl')
    train_df = pd.read_csv('./data/train.csv')

    # Create predictions for Store 1, Item 5 for January 2018
    dates = pd.date_range('2018-01-01', '2018-01-31')
    test_df = pd.DataFrame({
        'date': dates,
        'store': 1,
        'item': 5
    })

    predictions = model.predict(test_df, historical_df=train_df)
    test_df['predicted_sales'] = predictions

    print(f"\nPredictions for Store 1, Item 5 in January 2018:")
    print(test_df.to_string(index=False))

    print(f"\nJanuary Statistics:")
    print(f"  Average Daily Sales: {predictions.mean():.2f}")
    print(f"  Total Month Sales:   {predictions.sum():.2f}")
    print()


def example_3_compare_stores():
    """Example 3: Compare predictions across different stores"""
    print("=" * 70)
    print("EXAMPLE 3: Compare Predictions Across Stores")
    print("=" * 70)

    model = SalesForecastingModel()
    model.load('sales_forecasting_model.pkl')
    train_df = pd.read_csv('./data/train.csv')

    # Predict for item 10 across all stores for first week of 2018
    dates = pd.date_range('2018-01-01', '2018-01-07')

    results = []
    for store_id in range(1, 11):
        test_df = pd.DataFrame({
            'date': dates,
            'store': store_id,
            'item': 10
        })
        predictions = model.predict(test_df, historical_df=train_df)

        results.append({
            'Store': store_id,
            'Avg_Daily_Sales': predictions.mean(),
            'Weekly_Total': predictions.sum(),
            'Min': predictions.min(),
            'Max': predictions.max()
        })

    results_df = pd.DataFrame(results)
    print(f"\nItem 10 - First Week of 2018 Predictions by Store:")
    print(results_df.to_string(index=False))
    print()


def example_4_seasonal_patterns():
    """Example 4: Analyze seasonal patterns"""
    print("=" * 70)
    print("EXAMPLE 4: Analyze Seasonal Patterns")
    print("=" * 70)

    model = SalesForecastingModel()
    model.load('sales_forecasting_model.pkl')
    train_df = pd.read_csv('./data/train.csv')

    # Predict for Store 1, Item 1 for Q1 2018
    dates = pd.date_range('2018-01-01', '2018-03-31')
    test_df = pd.DataFrame({
        'date': dates,
        'store': 1,
        'item': 1
    })

    predictions = model.predict(test_df, historical_df=train_df)
    test_df['predicted_sales'] = predictions
    test_df['month'] = pd.to_datetime(test_df['date']).dt.month
    test_df['day_of_week'] = pd.to_datetime(test_df['date']).dt.day_name()

    # Monthly averages
    monthly_avg = test_df.groupby('month')['predicted_sales'].mean()
    print(f"\nMonthly Average Sales (Store 1, Item 1):")
    for month, avg in monthly_avg.items():
        month_name = ['Jan', 'Feb', 'Mar'][month - 1]
        print(f"  {month_name}: {avg:.2f}")

    # Day of week patterns
    dow_avg = test_df.groupby('day_of_week')['predicted_sales'].mean()
    print(f"\nDay of Week Average Sales:")
    for dow in ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']:
        if dow in dow_avg.index:
            print(f"  {dow}: {dow_avg[dow]:.2f}")
    print()


def example_5_train_new_model():
    """Example 5: Train a new model from scratch"""
    print("=" * 70)
    print("EXAMPLE 5: Train a New Model from Scratch")
    print("=" * 70)

    # Load training data
    train_df = pd.read_csv('./data/train.csv')

    # Use only recent data (last 2 years) for faster training
    train_df['date'] = pd.to_datetime(train_df['date'])
    cutoff_date = train_df['date'].max() - timedelta(days=730)
    recent_train = train_df[train_df['date'] >= cutoff_date].copy()

    print(f"\nTraining on recent data:")
    print(f"  Date range: {recent_train['date'].min()} to {recent_train['date'].max()}")
    print(f"  Samples: {len(recent_train)}")

    # Initialize and train
    model = SalesForecastingModel()

    print("\nTraining model...")
    history = model.train(recent_train, validation_split=0.15)

    print(f"\nModel Performance:")
    print(f"  Validation RMSE: {history['val_rmse']:.4f}")
    print(f"  Validation MAE:  {history['val_mae']:.4f}")

    # Save model
    model.save('recent_model.pkl')
    print(f"\nModel saved to recent_model.pkl")
    print()


def example_6_batch_prediction():
    """Example 6: Batch predictions for all store-item combinations"""
    print("=" * 70)
    print("EXAMPLE 6: Batch Predictions")
    print("=" * 70)

    model = SalesForecastingModel()
    model.load('sales_forecasting_model.pkl')
    train_df = pd.read_csv('./data/train.csv')

    # Create predictions for first week of 2018 for stores 1-3, items 1-5
    dates = pd.date_range('2018-01-01', '2018-01-07')

    batch_data = []
    for store in range(1, 4):
        for item in range(1, 6):
            for date in dates:
                batch_data.append({
                    'date': date,
                    'store': store,
                    'item': item
                })

    batch_df = pd.DataFrame(batch_data)
    predictions = model.predict(batch_df, historical_df=train_df)
    batch_df['predicted_sales'] = predictions

    # Summarize by store-item
    summary = batch_df.groupby(['store', 'item'])['predicted_sales'].agg(['mean', 'sum']).round(2)
    summary.columns = ['Avg_Daily', 'Weekly_Total']

    print(f"\nWeekly Summary (First week of 2018):")
    print(summary.to_string())
    print()


def main():
    """Run all examples"""
    examples = [
        example_1_basic_prediction,
        example_2_specific_store_item,
        example_3_compare_stores,
        example_4_seasonal_patterns,
        # example_5_train_new_model,  # Commented out as it takes time
        example_6_batch_prediction
    ]

    for i, example in enumerate(examples, 1):
        try:
            example()
        except Exception as e:
            print(f"Error in example {i}: {e}")
            print()

    print("=" * 70)
    print("All examples completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
