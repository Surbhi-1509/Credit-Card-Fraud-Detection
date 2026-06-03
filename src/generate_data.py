"""
Generate synthetic credit card fraud dataset similar to the Kaggle Credit Card Fraud dataset.
Features V1-V28 are PCA-transformed, Amount and Time are original.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def generate_fraud_data(n_samples=10000, fraud_ratio=0.02, random_state=42):
    np.random.seed(random_state)

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # --- Legitimate transactions ---
    legit_V = np.random.randn(n_legit, 28)
    legit_amount = np.random.exponential(scale=80, size=n_legit)
    legit_time = np.sort(np.random.uniform(0, 172800, n_legit))

    # --- Fraudulent transactions (slightly shifted distributions) ---
    fraud_V = np.random.randn(n_fraud, 28)
    fraud_V[:, 0] -= 2.5   # V1 strongly negative for fraud
    fraud_V[:, 1] += 2.0   # V2 positive for fraud
    fraud_V[:, 2] -= 3.0   # V3 very negative
    fraud_V[:, 3] += 1.5
    fraud_V[:, 9] -= 2.0
    fraud_V[:, 10] += 3.0
    fraud_amount = np.random.exponential(scale=120, size=n_fraud) + 50
    fraud_time = np.random.uniform(0, 172800, n_fraud)

    # --- Combine ---
    V_all = np.vstack([legit_V, fraud_V])
    amounts = np.concatenate([legit_amount, fraud_amount])
    times = np.concatenate([legit_time, fraud_time])
    labels = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])

    cols = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(V_all, columns=cols)
    df["Amount"] = amounts
    df["Time"] = times
    df["Class"] = labels.astype(int)

    # Shuffle
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_fraud_data(n_samples=15000)
    df.to_csv("data/creditcard.csv", index=False)
    print(f"Dataset saved: {df.shape}")
    print(f"Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")
    print(df.head())
