"""
Step 4 – Exploratory Data Analysis (EDA)
Analyses patterns and relationships between features and churn.
All plots saved to reports/

Key insights examined:
  1. Overall churn rate
  2. Churn by Region
  3. Churn by Plan Type
  4. Churn vs Usage Hours (distribution)
  5. Churn vs Monthly Spend (distribution)
  6. Churn vs Number of Complaints
  7. Feature correlation heatmap
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("reports", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")


def load_data():
    return pd.read_csv("data/features/feature_data.csv")


# ── Helper ─────────────────────────────────────────────────────────────────────
def save_fig(name):
    path = f"reports/{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def run_eda(df: pd.DataFrame):
    print("\n--- EDA ---")
    print(f"  Dataset shape: {df.shape}")
    print(f"  Churn rate   : {df['Churn'].mean():.2%}")
    print(f"\n  Churn by PlanType:\n{df.groupby('PlanType')['Churn'].mean().round(3)}")
    print(f"\n  Churn by Region:\n{df.groupby('Region')['Churn'].mean().round(3)}")

    # 1. Churn distribution (pie)
    fig, ax = plt.subplots(figsize=(5, 5))
    df['Churn'].value_counts().plot.pie(
        labels=['Retained', 'Churned'],
        autopct='%1.1f%%',
        colors=['#4CAF50', '#F44336'],
        ax=ax
    )
    ax.set_title('Overall Churn Distribution')
    ax.set_ylabel('')
    save_fig('01_churn_distribution')

    # 2. Churn rate by Region
    fig, ax = plt.subplots(figsize=(7, 4))
    region_churn = df.groupby('Region')['Churn'].mean().sort_values(ascending=False)
    region_churn.plot(kind='bar', color='#2196F3', edgecolor='black', ax=ax)
    ax.set_title('Churn Rate by Region')
    ax.set_ylabel('Churn Rate')
    ax.set_xlabel('Region')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    save_fig('02_churn_by_region')

    # 3. Churn rate by Plan Type
    fig, ax = plt.subplots(figsize=(7, 4))
    plan_churn = df.groupby('PlanType')['Churn'].mean().sort_values(ascending=False)
    plan_churn.plot(kind='bar', color='#9C27B0', edgecolor='black', ax=ax)
    ax.set_title('Churn Rate by Plan Type')
    ax.set_ylabel('Churn Rate')
    ax.set_xlabel('Plan Type')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    save_fig('03_churn_by_plan_type')

    # 4. Usage Hours distribution: Churn vs Retained
    fig, ax = plt.subplots(figsize=(8, 4))
    df[df['Churn'] == 0]['UsageHours'].plot(kind='kde', label='Retained', color='#4CAF50', ax=ax)
    df[df['Churn'] == 1]['UsageHours'].plot(kind='kde', label='Churned',  color='#F44336', ax=ax)
    ax.set_title('Usage Hours Distribution: Churn vs Retained')
    ax.set_xlabel('Usage Hours')
    ax.legend()
    save_fig('04_usage_hours_distribution')

    # 5. Monthly Spend distribution: Churn vs Retained
    fig, ax = plt.subplots(figsize=(8, 4))
    df[df['Churn'] == 0]['MonthlySpend'].plot(kind='kde', label='Retained', color='#4CAF50', ax=ax)
    df[df['Churn'] == 1]['MonthlySpend'].plot(kind='kde', label='Churned',  color='#F44336', ax=ax)
    ax.set_title('Monthly Spend Distribution: Churn vs Retained')
    ax.set_xlabel('Monthly Spend ($)')
    ax.legend()
    save_fig('05_monthly_spend_distribution')

    # 6. Number of Complaints vs Churn (boxplot)
    fig, ax = plt.subplots(figsize=(7, 4))
    df.boxplot(column='NumComplaints', by='Churn', ax=ax,
               boxprops=dict(color='#2196F3'),
               medianprops=dict(color='red'))
    ax.set_title('Complaints by Churn Status')
    ax.set_xlabel('Churn (0=Retained, 1=Churned)')
    ax.set_ylabel('Number of Complaints')
    plt.suptitle('')
    save_fig('06_complaints_vs_churn')

    # 7. Correlation heatmap
    numeric_cols = [
        'Tenure', 'MonthlySpend', 'UsageHours', 'NumComplaints',
        'DaysSinceActive', 'ComplaintFlag', 'Churn'
    ]
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, ax=ax)
    ax.set_title('Feature Correlation Heatmap')
    save_fig('07_correlation_heatmap')

    print("\nEDA complete. All plots saved to reports/")


if __name__ == "__main__":
    df = load_data()
    run_eda(df)
