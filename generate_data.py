"""
Step 1 – Data Generation
Simulates raw source data that would be ingested via Azure Data Factory.
Saves CSVs to data/raw/ (Bronze Layer in Azure Data Lake).
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)
n = 1000

os.makedirs("data/raw", exist_ok=True)

# ── CRM Data ──────────────────────────────────────────────────────────────────
signup_dates = [
    datetime(2020, 1, 1) + timedelta(days=random.randint(0, 1000))
    for _ in range(n)
]
crm_data = pd.DataFrame({
    'CustomerID': range(101, 101 + n),
    'Name':       [f'Customer_{i}' for i in range(n)],
    'Region':     np.random.choice(['North', 'South', 'East', 'West'], n),
    'PlanType':   np.random.choice(['Basic', 'Standard', 'Premium'], n, p=[0.5, 0.3, 0.2]),
    'SignupDate': signup_dates,
})

# ── Transaction Data ──────────────────────────────────────────────────────────
transaction_data = pd.DataFrame({
    'CustomerID':       range(101, 101 + n),
    'MonthlySpend':     np.random.randint(20, 500, n),
    'UsageHours':       np.random.randint(1, 100, n),
    'LastActivityDate': [
        datetime.now() - timedelta(days=random.randint(0, 180))
        for _ in range(n)
    ],
})

# ── Support Tickets ───────────────────────────────────────────────────────────
support_data = pd.DataFrame({
    'CustomerID':    range(101, 101 + n),
    'NumComplaints': np.random.randint(0, 10, n),
})

# ── Churn Labels ──────────────────────────────────────────────────────────────
# Business logic: high complaints + low usage + low spend → higher churn probability
churn_score = (
    (support_data['NumComplaints'] > 4).astype(int)     * 0.4 +
    (transaction_data['UsageHours'] < 20).astype(int)   * 0.3 +
    (transaction_data['MonthlySpend'] < 80).astype(int) * 0.3
)
churn_labels = pd.DataFrame({
    'CustomerID': range(101, 101 + n),
    'Churn':      (churn_score + np.random.uniform(0, 0.3, n) > 0.5).astype(int),
})

# ── Save to Bronze Layer ──────────────────────────────────────────────────────
crm_data.to_csv('data/raw/crm_data.csv', index=False)
transaction_data.to_csv('data/raw/transaction_data.csv', index=False)
support_data.to_csv('data/raw/support_data.csv', index=False)
churn_labels.to_csv('data/raw/churn_labels.csv', index=False)

print("Data generated and saved to data/raw/")
print(f"  Total customers : {n}")
print(f"  Churn rate      : {churn_labels['Churn'].mean():.2%}")
