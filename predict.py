"""
Sales Prediction Script

This script loads a trained model and makes predictions on new data.
It can generate predictions for any date range given store and item combinations.
"""

import pandas as pd
import numpy as np
import argparse
from sales_forecasting_model import SalesForecastingModel


def predict_sales(test_csv_path, train_csv_path, model_path, output_path):
    """
    Generate sales predictions for test data.

    Args:
        test_csv_path: Path to test CSV file (with date, store, item columns)
        train_csv_path: Path to training CSV file (needed for lag features)
        model_path: Path to saved model
        output_path: Path to save predictions

    Returns:
        DataFrame with predictions
    """
    print("Sales Prediction Pipeline")
    print("=" * 60)

    # Load test data
    print(f"\nLoading test data from {test_csv_path}...")
    test_df = pd.read_csv(test_csv_path)
    print(f"Test data shape: {test_df.shape}")

    if 'date' in test_df.columns:
        print(f"Date range: {test_df['date'].min()} to {test_df['date'].max()}")

    # Load training data (needed for lag features)
    print(f"\nLoading training data from {train_csv_path}...")
    train_df = pd.read_csv(train_csv_path)
    print(f"Training data shape: {train_df.shape}")
    print(f"Training date range: {train_df['date'].min()} to {train_df['date'].max()}")

    # Load model
    print(f"\nLoading model from {model_path}...")
    model = SalesForecastingModel()
    model.load(model_path)

    # Make predictions
    print("\nGenerating predictions...")
    predictions = model.predict(test_df, historical_df=train_df)

    # Create output DataFrame
    result_df = test_df.copy()
    result_df['sales'] = predictions

    # If test data has 'id' column, format for submission
    if 'id' in test_df.columns:
        submission = test_df[['id']].copy()
        submission['sales'] = predictions
        submission.to_csv(output_path, index=False)
        print(f"\nSubmission saved to {output_path}")
        print(f"Submission shape: {submission.shape}")

        # Show statistics
        print("\nPrediction Statistics:")
        print(f"  Mean:   {predictions.mean():.2f}")
        print(f"  Median: {np.median(predictions):.2f}")
        print(f"  Min:    {predictions.min():.2f}")
        print(f"  Max:    {predictions.max():.2f}")
        print(f"  Std:    {predictions.std():.2f}")

        return submission
    else:
        result_df.to_csv(output_path, index=False)
        print(f"\nPredictions saved to {output_path}")
        return result_df


def predict_custom_dates(store_id, item_id, start_date, end_date,
                         train_csv_path, model_path):
    """
    Generate predictions for custom date range for a specific store-item combination.

    Args:
        store_id: Store ID
        item_id: Item ID
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        train_csv_path: Path to training CSV
        model_path: Path to saved model

    Returns:
        DataFrame with predictions
    """
    print(f"\nGenerating predictions for Store {store_id}, Item {item_id}")
    print(f"Date range: {start_date} to {end_date}")

    # Create date range
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    test_df = pd.DataFrame({
        'date': dates,
        'store': store_id,
        'item': item_id
    })

    # Load training data
    train_df = pd.read_csv(train_csv_path)

    # Load model and predict
    model = SalesForecastingModel()
    model.load(model_path)

    predictions = model.predict(test_df, historical_df=train_df)
    test_df['sales'] = predictions

    return test_df


def main():
    """Main function with CLI interface."""
    parser = argparse.ArgumentParser(description='Sales Forecasting Prediction')

    parser.add_argument('--test', type=str, default='./data/test.csv',
                        help='Path to test data CSV')
    parser.add_argument('--train', type=str, default='./data/train.csv',
                        help='Path to training data CSV')
    parser.add_argument('--model', type=str, default='sales_forecasting_model.pkl',
                        help='Path to trained model')
    parser.add_argument('--output', type=str, default='submission.csv',
                        help='Path to save predictions')

    # Custom prediction options
    parser.add_argument('--store', type=int, help='Store ID for custom prediction')
    parser.add_argument('--item', type=int, help='Item ID for custom prediction')
    parser.add_argument('--start-date', type=str, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, help='End date (YYYY-MM-DD)')

    args = parser.parse_args()

    # Check if custom prediction is requested
    if args.store and args.item and args.start_date and args.end_date:
        result = predict_custom_dates(
            args.store, args.item, args.start_date, args.end_date,
            args.train, args.model
        )
        print("\nPredictions:")
        print(result.to_string(index=False))

        # Optionally save
        if args.output:
            result.to_csv(args.output, index=False)
            print(f"\nSaved to {args.output}")
    else:
        # Standard prediction on test file
        predict_sales(args.test, args.train, args.model, args.output)

    print("\n" + "=" * 60)
    print("Prediction complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
