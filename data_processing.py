"""
Step 2 – Data Processing (Silver Layer)
Simulates what Databricks + PySpark would do:
  - Remove duplicates
  - Handle null / missing values
  - Standardise formats
  - Join all source datasets into one clean table
Output saved to data/processed/merged_data.csv
"""

import pandas as pd
import os

os.makedirs("data/processed", exist_ok=True)


def load_raw_data():
    crm         = pd.read_csv("data/raw/crm_data.csv")
    transactions = pd.read_csv("data/raw/transaction_data.csv")
    support      = pd.read_csv("data/raw/support_data.csv")
    churn        = pd.read_csv("data/raw/churn_labels.csv")
    print(f"Loaded raw data — CRM: {len(crm)}, Transactions: {len(transactions)}, "
          f"Support: {len(support)}, Churn: {len(churn)}")
    return crm, transactions, support, churn


def clean_crm(df):
    before = len(df)
    df = df.drop_duplicates(subset='CustomerID')
    df['SignupDate'] = pd.to_datetime(df['SignupDate'])
    df['Region']   = df['Region'].str.strip().str.title()
    df['PlanType'] = df['PlanType'].str.strip().str.title()
    # Fill any missing region with 'Unknown'
    df['Region']   = df['Region'].fillna('Unknown')
    print(f"  CRM     : {before} -> {len(df)} rows after dedup")
    return df


def clean_transactions(df):
    before = len(df)
    df = df.drop_duplicates(subset='CustomerID')
    df['LastActivityDate'] = pd.to_datetime(df['LastActivityDate'])
    # Cap negative spend/hours at 0 (data quality guard)
    df['MonthlySpend'] = df['MonthlySpend'].clip(lower=0)
    df['UsageHours']   = df['UsageHours'].clip(lower=0)
    print(f"  Transactions: {before} -> {len(df)} rows after dedup")
    return df


def clean_support(df):
    before = len(df)
    df = df.drop_duplicates(subset='CustomerID')
    df['NumComplaints'] = df['NumComplaints'].fillna(0).astype(int)
    print(f"  Support : {before} -> {len(df)} rows after dedup")
    return df


def merge_datasets(crm, transactions, support, churn):
    df = crm.merge(transactions, on='CustomerID', how='inner')
    df = df.merge(support,      on='CustomerID', how='inner')
    df = df.merge(churn,        on='CustomerID', how='inner')
    print(f"  Merged  : {len(df)} rows, {df.shape[1]} columns")
    return df


def process():
    print("\n--- Data Processing (Silver Layer) ---")
    crm, transactions, support, churn = load_raw_data()

    crm          = clean_crm(crm)
    transactions = clean_transactions(transactions)
    support      = clean_support(support)

    merged = merge_datasets(crm, transactions, support, churn)

    # Final null check
    null_counts = merged.isnull().sum()
    if null_counts.any():
        print("  Nulls found:\n", null_counts[null_counts > 0])
    else:
        print("  No nulls in merged dataset")

    merged.to_csv("data/processed/merged_data.csv", index=False)
    print("Processed data saved to data/processed/merged_data.csv")
    return merged


if __name__ == "__main__":
    process()
