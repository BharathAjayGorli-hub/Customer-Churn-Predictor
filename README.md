# Customer Churn Prediction

An end-to-end machine learning pipeline to predict customers likely to leave a service,
built locally in Python — structured to mirror how it would work in an Azure production environment.

---

## What This Project Actually Is

This project is built **entirely in Python, running locally on your machine**.
There is no actual Azure Data Factory, Databricks cluster, or Power BI dashboard.

However, the folder structure and pipeline steps are **deliberately designed to reflect
the Medallion Architecture** used in real Azure data engineering projects:

| What we built (local) | What it maps to in Azure |
|---|---|
| `generate_data.py` saves CSVs to `data/raw/` | ADF ingests source data into ADLS Bronze layer |
| `data_processing.py` cleans and merges data into `data/processed/` | Databricks + PySpark Silver layer transformation |
| `feature_engineering.py` creates ML features into `data/features/` | Databricks Gold layer / feature store |
| `eda.py` generates plots | Power BI / Databricks notebooks |
| `model_training.py` trains and saves models | Azure ML / Databricks MLflow |

This means you can **explain the architecture concepts clearly in an interview**
because your code structure actually demonstrates them — even without a live Azure environment.

---

## Project Overview

| Item | Detail |
|---|---|
| Goal | Predict customer churn from CRM, transaction, and support data |
| Dataset | 1,000 synthetic customers, ~43% churn rate |
| Models | Logistic Regression (baseline), Random Forest (advanced) |
| Key Metric | **Recall** — minimise missed churners |
| Tech Stack | Python, Pandas, Scikit-learn, Matplotlib, Seaborn |

---

## Medallion Architecture (Concept → Local Implementation)

```
CONCEPT (Azure)
─────────────────────────────────────────────────────────────────────
  Source Data  ──►  Bronze Layer  ──►  Silver Layer  ──►  Gold Layer
  (CRM, etc.)       (Raw ingest)       (Cleaned)          (Features)
  via ADF           ADLS               Databricks         ML / BI

LOCAL EQUIVALENT (this project)
─────────────────────────────────────────────────────────────────────
  generate_data.py  ──►  data/raw/  ──►  data/processed/  ──►  data/features/
  (simulates ADF)        (Bronze)         (Silver)               (Gold)
```

---

## Project Structure

```
Customer_Churn_Prediction/
│
├── generate_data.py         # Simulates ADF: produces raw source CSVs
├── data_processing.py       # Simulates Databricks Silver: cleans, deduplicates, merges
├── feature_engineering.py   # Simulates Databricks Gold: engineers ML features
├── eda.py                   # Exploratory data analysis — 7 plots saved to reports/
├── model_training.py        # Trains Logistic Regression + Random Forest, saves models
├── pipeline.py              # Runs all 5 steps end-to-end
│
├── data/
│   ├── raw/                 # Bronze: crm_data, transaction_data, support_data, churn_labels
│   ├── processed/           # Silver: merged_data.csv (cleaned, joined)
│   └── features/            # Gold: feature_data.csv (ready for ML)
│
├── models/
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
└── reports/
    ├── 01_churn_distribution.png
    ├── 02_churn_by_region.png
    ├── 03_churn_by_plan_type.png
    ├── 04_usage_hours_distribution.png
    ├── 05_monthly_spend_distribution.png
    ├── 06_complaints_vs_churn.png
    ├── 07_correlation_heatmap.png
    ├── confusion_matrices.png
    ├── model_comparison.png
    └── feature_importance.png
```

---

## Setup

**Requirements:** Python 3.8+

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## How to Run

### Full pipeline
```bash
python pipeline.py
```

### Individual steps
```bash
python generate_data.py       # Step 1 - Generate raw data  (data/raw/)
python data_processing.py     # Step 2 - Clean and merge    (data/processed/)
python feature_engineering.py # Step 3 - Engineer features  (data/features/)
python eda.py                 # Step 4 - EDA plots           (reports/)
python model_training.py      # Step 5 - Train models        (models/)
```

---

## Data Sources

| File | Columns |
|---|---|
| `crm_data.csv` | CustomerID, Name, Region, PlanType, SignupDate |
| `transaction_data.csv` | CustomerID, MonthlySpend, UsageHours, LastActivityDate |
| `support_data.csv` | CustomerID, NumComplaints |
| `churn_labels.csv` | CustomerID, Churn (0 = Retained, 1 = Churned) |

---

## Feature Engineering

| Feature | How it's created | Why it matters |
|---|---|---|
| `Tenure` | Reference date - SignupDate (days) | Longer tenure = lower churn risk |
| `DaysSinceActive` | Reference date - LastActivityDate | High = disengaged customer |
| `ComplaintFlag` | 1 if NumComplaints > 4 | Strong churn signal |
| `SpendCategory` | Bucketed: Low / Medium / High | Low spenders churn more |
| `UsageCategory` | Bucketed: Low / Medium / High | Low usage = low engagement |

---

## Model Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 81.0% | 0.750 | **0.837** | 0.791 |
| Random Forest | 80.5% | 0.742 | **0.837** | 0.787 |

**Why Recall is the primary metric:**
Missing a churner = permanent revenue loss.
A false alarm = wasted retention offer (much cheaper).
So we optimise for Recall — catch as many churners as possible.

---

## EDA Insights

- **Churn rate:** 43.2% overall
- **Basic plan** customers churn more than Premium (~45% vs ~40%)
- **North and West** regions show higher churn than South
- Customers with **> 4 complaints** are significantly more likely to churn
- **Low usage** (< 20 hrs/month) strongly correlates with churn
- **Low monthly spend** (< $80) correlates with churn

---

## How to Explain This in an Interview

### If asked: "Did you actually use ADF and Databricks?"

Honest answer:
> "I built the project locally in Python to demonstrate the full pipeline logic.
> The folder structure follows the Medallion Architecture — raw data in Bronze,
> cleaned data in Silver, feature-engineered data in Gold — which is exactly how
> it would be structured in Azure. The processing logic in data_processing.py
> mirrors what you would write as PySpark in Databricks, and generate_data.py
> simulates what ADF would ingest from source systems."

### If asked: "What would change to deploy this on Azure?"

> "The Python/Pandas code would be converted to PySpark for Databricks notebooks.
> ADF pipelines would replace generate_data.py to pull from real source systems like
> SQL Server or Salesforce. The CSVs would live in Azure Data Lake Storage Gen2.
> Models would be tracked with MLflow in Azure ML, and the feature_data.csv output
> would be connected to Power BI for dashboards."

---

## Power BI Dashboards (if deployed)

The `data/features/feature_data.csv` output would feed these Power BI visuals:

- Churn rate by Region (filled map)
- Churn rate by Plan Type (bar chart)
- High-risk customer list (table with churn probability score)
- Monthly churn trend (line chart)
- Top influencing features (decomposition tree)
