"""
Step 3 – Feature Engineering (Gold Layer)
Creates meaningful features from the cleaned merged dataset.
These features directly feed the ML models.

Key features created:
  - Tenure          : days since signup (longer tenure = lower churn risk)
  - DaysSinceActive : recency of last activity (high = disengaged)
  - SpendCategory   : bucketed spend (Low / Medium / High)
  - ComplaintFlag   : binary flag for customers with > 4 complaints
  - UsageCategory   : bucketed usage hours (Low / Medium / High)
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

os.makedirs("data/features", exist_ok=True)

REFERENCE_DATE = datetime(2023, 1, 1)   # Fixed reference so results are reproducible


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Feature Engineering (Gold Layer) ---")
    df = df.copy()

    # ── Tenure (days) ─────────────────────────────────────────────────────────
    df['SignupDate'] = pd.to_datetime(df['SignupDate'])
    df['Tenure'] = (REFERENCE_DATE - df['SignupDate']).dt.days
    print("  + Tenure (days since signup)")

    # ── Recency ───────────────────────────────────────────────────────────────
    df['LastActivityDate'] = pd.to_datetime(df['LastActivityDate'])
    df['DaysSinceActive'] = (REFERENCE_DATE - df['LastActivityDate']).dt.days.clip(lower=0)
    print("  + DaysSinceActive")

    # ── Spend Category ────────────────────────────────────────────────────────
    df['SpendCategory'] = pd.cut(
        df['MonthlySpend'],
        bins=[0, 80, 200, 500],
        labels=['Low', 'Medium', 'High']
    )
    print("  + SpendCategory (Low / Medium / High)")

    # ── Complaint Flag ────────────────────────────────────────────────────────
    df['ComplaintFlag'] = (df['NumComplaints'] > 4).astype(int)
    print("  + ComplaintFlag (1 if >4 complaints)")

    # ── Usage Category ────────────────────────────────────────────────────────
    df['UsageCategory'] = pd.cut(
        df['UsageHours'],
        bins=[0, 20, 60, 100],
        labels=['Low', 'Medium', 'High']
    )
    print("  + UsageCategory (Low / Medium / High)")

    # ── Encode Categoricals for ML ────────────────────────────────────────────
    df['PlanType_enc']      = df['PlanType'].map({'Basic': 0, 'Standard': 1, 'Premium': 2})
    df['Region_enc']        = df['Region'].map({'North': 0, 'South': 1, 'East': 2, 'West': 3})
    df['SpendCategory_enc'] = df['SpendCategory'].map({'Low': 0, 'Medium': 1, 'High': 2})
    df['UsageCategory_enc'] = df['UsageCategory'].map({'Low': 0, 'Medium': 1, 'High': 2})
    print("  + Encoded categorical columns for ML")

    df.to_csv("data/features/feature_data.csv", index=False)
    print(f"Feature data saved to data/features/feature_data.csv  ({df.shape[0]} rows, {df.shape[1]} cols)")
    return df


def get_feature_columns():
    """Returns the list of numeric feature columns used for model training."""
    return [
        'Tenure',
        'MonthlySpend',
        'UsageHours',
        'NumComplaints',
        'DaysSinceActive',
        'ComplaintFlag',
        'PlanType_enc',
        'Region_enc',
        'SpendCategory_enc',
        'UsageCategory_enc',
    ]


if __name__ == "__main__":
    df = pd.read_csv("data/processed/merged_data.csv")
    engineer_features(df)
