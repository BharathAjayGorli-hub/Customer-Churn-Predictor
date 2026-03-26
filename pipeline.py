"""
Main Pipeline – runs all steps end-to-end.

Workflow (mirrors Azure production pipeline):
  Step 1 → generate_data.py        : Generate raw source data  (Bronze layer)
  Step 2 → data_processing.py      : Clean & merge data        (Silver layer)
  Step 3 → feature_engineering.py  : Engineer features         (Gold layer)
  Step 4 → eda.py                  : Exploratory data analysis
  Step 5 → model_training.py       : Train & evaluate models

Run:
    python pipeline.py
"""

import time

from generate_data      import *       # noqa: F401,F403  (side-effect: saves raw CSVs)
from data_processing    import process
from feature_engineering import engineer_features
from eda                import run_eda, load_data as eda_load
from model_training     import train

import pandas as pd


def main():
    start = time.time()
    print("=" * 55)
    print("  Customer Churn Prediction Pipeline")
    print("=" * 55)

    # Step 1 – already executed by the import above (generate_data side-effect)
    print("\n[Step 1] Raw data generated (data/raw/)")

    # Step 2 – Data Processing
    merged = process()

    # Step 3 – Feature Engineering
    featured = engineer_features(merged)

    # Step 4 – EDA
    run_eda(featured)

    # Step 5 – Model Training
    train()

    elapsed = time.time() - start
    print("\n" + "=" * 55)
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print("  Outputs:")
    print("    data/raw/            — raw source CSVs")
    print("    data/processed/      — cleaned merged data")
    print("    data/features/       — engineered feature set")
    print("    reports/             — EDA plots + model charts")
    print("    models/              — trained model files (.pkl)")
    print("=" * 55)


if __name__ == "__main__":
    main()
