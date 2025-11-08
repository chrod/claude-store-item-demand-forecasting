"""
Sales Forecasting Model

This module provides a complete pipeline for forecasting store-item sales using
LightGBM with engineered time series features.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')


class SalesForecastingModel:
    """
    Time series forecasting model for store-item sales prediction.

    Features:
    - Lag features (previous days' sales)
    - Rolling statistics (mean, std, min, max)
    - Date-based features (day, month, year, day of week)
    - Fourier features (sine/cosine transforms for seasonality)
      * Yearly seasonality (3 harmonics)
      * Weekly seasonality (2 harmonics)
      * Monthly seasonality (2 harmonics)
    - Store-item-specific seasonal patterns (historical monthly/weekly averages)
    """

    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.target_column = 'sales'
        self.seasonal_patterns = None  # Store historical seasonal patterns

    def create_features(self, df, is_training=True, use_stored_patterns=False):
        """
        Create time series features for the model.

        Args:
            df: DataFrame with columns ['date', 'store', 'item', 'sales']
            is_training: Boolean indicating if this is training data
            use_stored_patterns: Use stored seasonal patterns for prediction

        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['store', 'item', 'date']).reset_index(drop=True)

        # Date features
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['dayofweek'] = df['date'].dt.dayofweek
        df['dayofyear'] = df['date'].dt.dayofyear
        df['weekofyear'] = df['date'].dt.isocalendar().week.astype(int)
        df['quarter'] = df['date'].dt.quarter

        # Is weekend
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

        # Is month start/end
        df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)

        # Fourier features for capturing seasonality
        # Yearly seasonality (annual cycle)
        df['year_sin_1'] = np.sin(2 * np.pi * df['dayofyear'] / 365.25)
        df['year_cos_1'] = np.cos(2 * np.pi * df['dayofyear'] / 365.25)
        df['year_sin_2'] = np.sin(4 * np.pi * df['dayofyear'] / 365.25)
        df['year_cos_2'] = np.cos(4 * np.pi * df['dayofyear'] / 365.25)
        df['year_sin_3'] = np.sin(6 * np.pi * df['dayofyear'] / 365.25)
        df['year_cos_3'] = np.cos(6 * np.pi * df['dayofyear'] / 365.25)

        # Weekly seasonality (7-day cycle)
        df['week_sin_1'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['week_cos_1'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
        df['week_sin_2'] = np.sin(4 * np.pi * df['dayofweek'] / 7)
        df['week_cos_2'] = np.cos(4 * np.pi * df['dayofweek'] / 7)

        # Monthly seasonality (within year)
        df['month_sin_1'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos_1'] = np.cos(2 * np.pi * df['month'] / 12)
        df['month_sin_2'] = np.sin(4 * np.pi * df['month'] / 12)
        df['month_cos_2'] = np.cos(4 * np.pi * df['month'] / 12)

        if is_training:
            # Lag features - previous days' sales
            for lag in [1, 2, 3, 7, 14, 28, 30, 60, 90]:
                df[f'sales_lag_{lag}'] = df.groupby(['store', 'item'])['sales'].shift(lag)

            # Rolling statistics
            for window in [7, 14, 30, 60, 90]:
                df[f'sales_rolling_mean_{window}'] = (
                    df.groupby(['store', 'item'])['sales']
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .mean()
                )
                df[f'sales_rolling_std_{window}'] = (
                    df.groupby(['store', 'item'])['sales']
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .std()
                )
                df[f'sales_rolling_min_{window}'] = (
                    df.groupby(['store', 'item'])['sales']
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .min()
                )
                df[f'sales_rolling_max_{window}'] = (
                    df.groupby(['store', 'item'])['sales']
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .max()
                )

            # Expanding statistics (all history)
            df['sales_expanding_mean'] = (
                df.groupby(['store', 'item'])['sales']
                .shift(1)
                .expanding(min_periods=1)
                .mean()
            )
            df['sales_expanding_std'] = (
                df.groupby(['store', 'item'])['sales']
                .shift(1)
                .expanding(min_periods=1)
                .std()
            )

            # Store-item-month aggregations
            df['year_month'] = df['date'].dt.to_period('M')
            monthly_stats = df.groupby(['store', 'item', 'year_month'])['sales'].agg(['mean', 'std', 'min', 'max'])
            monthly_stats.columns = ['monthly_mean', 'monthly_std', 'monthly_min', 'monthly_max']
            df = df.merge(monthly_stats, on=['store', 'item', 'year_month'], how='left')
            df = df.drop('year_month', axis=1)

            # Store-item-specific seasonal patterns (historical averages by month and day of week)
            # Compute and store seasonal patterns during training
            month_patterns = df.groupby(['store', 'item', 'month'])['sales'].mean().reset_index()
            month_patterns.columns = ['store', 'item', 'month', 'store_item_month_avg']

            dow_patterns = df.groupby(['store', 'item', 'dayofweek'])['sales'].mean().reset_index()
            dow_patterns.columns = ['store', 'item', 'dayofweek', 'store_item_dow_avg']

            # Merge patterns into main dataframe
            df = df.merge(month_patterns, on=['store', 'item', 'month'], how='left')
            df = df.merge(dow_patterns, on=['store', 'item', 'dayofweek'], how='left')

            # Store patterns for later use during prediction
            self.seasonal_patterns = {
                'month': month_patterns,
                'dow': dow_patterns
            }
        elif use_stored_patterns and self.seasonal_patterns is not None:
            # During prediction, use stored patterns from training
            df = df.merge(
                self.seasonal_patterns['month'],
                on=['store', 'item', 'month'],
                how='left'
            )
            df = df.merge(
                self.seasonal_patterns['dow'],
                on=['store', 'item', 'dayofweek'],
                how='left'
            )
            # Fill missing patterns with 0 (for unseen store-item combinations)
            df['store_item_month_avg'] = df['store_item_month_avg'].fillna(0)
            df['store_item_dow_avg'] = df['store_item_dow_avg'].fillna(0)

        return df

    def prepare_features_for_prediction(self, df, historical_df):
        """
        Prepare features for prediction using historical data for lag features.

        Args:
            df: Future dates DataFrame to predict
            historical_df: Historical data with sales

        Returns:
            DataFrame ready for prediction
        """
        df = df.copy()
        historical_df = historical_df.copy()

        # Combine historical and future data
        df['date'] = pd.to_datetime(df['date'])
        historical_df['date'] = pd.to_datetime(historical_df['date'])

        # Compute seasonal patterns from historical data if not already stored
        if self.seasonal_patterns is None:
            historical_df_temp = historical_df.copy()
            historical_df_temp['month'] = pd.to_datetime(historical_df_temp['date']).dt.month
            historical_df_temp['dayofweek'] = pd.to_datetime(historical_df_temp['date']).dt.dayofweek

            month_patterns = historical_df_temp.groupby(['store', 'item', 'month'])['sales'].mean().reset_index()
            month_patterns.columns = ['store', 'item', 'month', 'store_item_month_avg']

            dow_patterns = historical_df_temp.groupby(['store', 'item', 'dayofweek'])['sales'].mean().reset_index()
            dow_patterns.columns = ['store', 'item', 'dayofweek', 'store_item_dow_avg']

            self.seasonal_patterns = {
                'month': month_patterns,
                'dow': dow_patterns
            }

        # Create a complete dataset
        combined = pd.concat([
            historical_df[['date', 'store', 'item', 'sales']],
            df[['date', 'store', 'item']].assign(sales=np.nan)
        ], ignore_index=True)

        combined = combined.sort_values(['store', 'item', 'date']).reset_index(drop=True)

        # Create features on combined data (for lag features)
        combined = self.create_features(combined, is_training=True, use_stored_patterns=False)

        # Extract only the future dates
        future_df = combined[combined['sales'].isna()].copy()

        # Now add the stored seasonal patterns to the future predictions
        # First ensure we have month and dayofweek
        if 'month' not in future_df.columns:
            future_df['month'] = pd.to_datetime(future_df['date']).dt.month
        if 'dayofweek' not in future_df.columns:
            future_df['dayofweek'] = pd.to_datetime(future_df['date']).dt.dayofweek

        # Drop any existing seasonal pattern columns and re-add from stored patterns
        if 'store_item_month_avg' in future_df.columns:
            future_df = future_df.drop('store_item_month_avg', axis=1)
        if 'store_item_dow_avg' in future_df.columns:
            future_df = future_df.drop('store_item_dow_avg', axis=1)

        future_df = future_df.merge(
            self.seasonal_patterns['month'],
            on=['store', 'item', 'month'],
            how='left'
        )
        future_df = future_df.merge(
            self.seasonal_patterns['dow'],
            on=['store', 'item', 'dayofweek'],
            how='left'
        )

        # Fill missing patterns with 0
        future_df['store_item_month_avg'] = future_df['store_item_month_avg'].fillna(0)
        future_df['store_item_dow_avg'] = future_df['store_item_dow_avg'].fillna(0)

        future_df = future_df.drop('sales', axis=1)

        return future_df

    def train(self, train_df, validation_split=0.15, params=None):
        """
        Train the LightGBM model.

        Args:
            train_df: Training DataFrame with features
            validation_split: Fraction of data to use for validation
            params: Optional LightGBM parameters

        Returns:
            Training history with metrics
        """
        print("Creating features...")
        train_df = self.create_features(train_df, is_training=True)

        # Remove rows with NaN (from lag features)
        train_df = train_df.dropna()

        # Define feature columns
        exclude_cols = ['date', 'sales']
        self.feature_columns = [col for col in train_df.columns if col not in exclude_cols]

        # Split data chronologically
        split_idx = int(len(train_df) * (1 - validation_split))
        train_data = train_df.iloc[:split_idx]
        val_data = train_df.iloc[split_idx:]

        X_train = train_data[self.feature_columns]
        y_train = train_data[self.target_column]
        X_val = val_data[self.feature_columns]
        y_val = val_data[self.target_column]

        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        print(f"Number of features: {len(self.feature_columns)}")

        # Default LightGBM parameters
        if params is None:
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'max_depth': -1,
                'min_child_samples': 20,
                'reg_alpha': 0.1,
                'reg_lambda': 0.1
            }

        # Create LightGBM datasets
        train_dataset = lgb.Dataset(X_train, label=y_train)
        val_dataset = lgb.Dataset(X_val, label=y_val, reference=train_dataset)

        # Train model
        print("Training model...")
        self.model = lgb.train(
            params,
            train_dataset,
            num_boost_round=1000,
            valid_sets=[train_dataset, val_dataset],
            valid_names=['train', 'valid'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=100)
            ]
        )

        # Calculate metrics
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        train_mae = mean_absolute_error(y_train, train_pred)
        val_mae = mean_absolute_error(y_val, val_pred)

        print(f"\n{'='*60}")
        print("Training Results:")
        print(f"{'='*60}")
        print(f"Train RMSE: {train_rmse:.4f}")
        print(f"Valid RMSE: {val_rmse:.4f}")
        print(f"Train MAE:  {train_mae:.4f}")
        print(f"Valid MAE:  {val_mae:.4f}")
        print(f"{'='*60}\n")

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importance()
        }).sort_values('importance', ascending=False)

        print("Top 20 Important Features:")
        print(feature_importance.head(20).to_string(index=False))

        return {
            'train_rmse': train_rmse,
            'val_rmse': val_rmse,
            'train_mae': train_mae,
            'val_mae': val_mae,
            'feature_importance': feature_importance
        }

    def predict(self, df, historical_df=None):
        """
        Make predictions on new data.

        Args:
            df: DataFrame with date, store, item columns
            historical_df: Historical data needed for lag features

        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        df = df.copy()

        if historical_df is not None:
            # Use historical data to create lag features
            df = self.prepare_features_for_prediction(df, historical_df)
        else:
            # Create features with stored seasonal patterns
            df = self.create_features(df, is_training=False, use_stored_patterns=True)

        # Ensure we have all required features
        missing_features = set(self.feature_columns) - set(df.columns)
        if missing_features:
            # Fill missing features with 0 (for prediction without historical data)
            for feature in missing_features:
                df[feature] = 0

        X = df[self.feature_columns]
        predictions = self.model.predict(X)

        # Ensure predictions are non-negative
        predictions = np.maximum(predictions, 0)

        return predictions

    def save(self, filepath='sales_forecasting_model.pkl'):
        """Save the trained model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")

        model_data = {
            'model': self.model,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'seasonal_patterns': self.seasonal_patterns
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")

    def load(self, filepath='sales_forecasting_model.pkl'):
        """Load a trained model from disk."""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.feature_columns = model_data['feature_columns']
        self.target_column = model_data['target_column']
        # Load seasonal patterns if available (for backward compatibility)
        self.seasonal_patterns = model_data.get('seasonal_patterns', None)
        print(f"Model loaded from {filepath}")


def main():
    """Main function to train the model."""
    print("Sales Forecasting Model Training")
    print("=" * 60)

    # Load training data
    print("\nLoading training data...")
    train_df = pd.read_csv('./data/train.csv')
    print(f"Training data shape: {train_df.shape}")
    print(f"Date range: {train_df['date'].min()} to {train_df['date'].max()}")
    print(f"Stores: {train_df['store'].nunique()}, Items: {train_df['item'].nunique()}")

    # Initialize and train model
    model = SalesForecastingModel()
    history = model.train(train_df, validation_split=0.15)

    # Save model
    model.save('sales_forecasting_model.pkl')

    print("\n" + "=" * 60)
    print("Model training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
