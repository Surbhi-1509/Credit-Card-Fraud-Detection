"""
Preprocessing and feature engineering for Credit Card Fraud Detection.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")


def load_data(filepath: str) -> pd.DataFrame:
    """Load credit card dataset."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} cols")
    print(f"[INFO] Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.3f}%)")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features."""
    df = df.copy()

    # Time-based features
    df["Hour"] = (df["Time"] / 3600).astype(int) % 24
    df["IsNight"] = ((df["Hour"] >= 22) | (df["Hour"] <= 6)).astype(int)

    # Amount features
    df["LogAmount"] = np.log1p(df["Amount"])
    df["AmountBucket"] = pd.cut(
        df["Amount"],
        bins=[0, 10, 50, 200, 500, np.inf],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)

    # Interaction features (top fraud-correlated V features)
    df["V1_V3"] = df["V1"] * df["V3"]
    df["V4_V11"] = df["V4"] * df["V11"]
    df["V14_V17"] = df["V14"] * df["V17"]

    return df


def preprocess(df: pd.DataFrame, test_size: float = 0.2, use_smote: bool = True, random_state: int = 42):
    """
    Full preprocessing pipeline:
    - Feature engineering
    - Scale Amount & Time
    - Train/test split
    - SMOTE for class imbalance
    Returns: X_train, X_test, y_train, y_test, feature_names
    """
    df = feature_engineering(df)

    # Drop raw columns we've transformed
    drop_cols = ["Time", "Amount"]
    feature_cols = [c for c in df.columns if c not in ["Class"] + drop_cols]

    X = df[feature_cols].values
    y = df["Class"].values

    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    print(f"[INFO] Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"[INFO] Train fraud: {y_train.sum()} | Test fraud: {y_test.sum()}")

    # SMOTE on training set only
    if use_smote:
        sm = SMOTE(random_state=random_state)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        print(f"[INFO] After SMOTE — Train: {X_train.shape}, Fraud: {y_train.sum()}")

    return X_train, X_test, y_train, y_test, feature_cols, scaler
