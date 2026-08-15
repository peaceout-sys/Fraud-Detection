"""
data_pipeline.py
-----------------
Loading, cleaning, and preparing the Kaggle Credit Card Fraud Detection
dataset (Time, V1-V28, Amount, Class) for modeling.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
284,807 transactions, 492 frauds (~0.172% positive class).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the raw CSV into a DataFrame."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"Fraud cases: {df['Class'].sum():,} "
          f"({df['Class'].mean() * 100:.4f}% of transactions)")
    return df


def basic_sanity_checks(df: pd.DataFrame) -> None:
    """Quick data-quality checks worth showing in a report/notebook."""
    print("\n--- Missing values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "None")

    print("\n--- Duplicate rows ---")
    print(df.duplicated().sum())

    print("\n--- Class balance ---")
    print(df['Class'].value_counts())


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    V1-V28 are already PCA components (anonymized), so there's limited
    room for manual feature engineering. We still add a few useful ones:
      - Amount is heavily right-skewed -> log-transform it.
      - Time is seconds since first transaction -> convert to hour-of-day,
        which can capture fraud patterns tied to time of day.
    """
    df = df.copy()
    df['Amount_log'] = np.log1p(df['Amount'])
    df['Hour'] = (df['Time'] // 3600) % 24
    return df


def split_and_scale(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Stratified train/test split (critical for imbalanced data - a random
    split can accidentally starve the test set of fraud cases), then scale
    Amount/Time-derived features. The V1-V28 PCA features are already
    roughly standardized by construction, so we leave them alone and only
    scale the engineered columns.
    """
    feature_cols = [c for c in df.columns if c not in ('Class', 'Time', 'Amount')]
    X = df[feature_cols]
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    cols_to_scale = ['Amount_log', 'Hour']
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    return X_train, X_test, y_train, y_test, scaler
