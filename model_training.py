"""
Step 5 – Model Training & Evaluation
Models trained:
  1. Logistic Regression  (baseline — linear, interpretable)
  2. Random Forest        (advanced — handles non-linear relationships)

Evaluation focus: RECALL (minimise false negatives — missing a churner is costly)

Outputs:
  - models/logistic_regression.pkl
  - models/random_forest.pkl
  - reports/model_comparison.png
  - reports/feature_importance.png
  - reports/confusion_matrices.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
sns.set_theme(style="whitegrid")

FEATURE_COLS = [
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
TARGET_COL = 'Churn'


def load_features():
    df = pd.read_csv("data/features/feature_data.csv")
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        'Model':     name,
        'Accuracy':  accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall':    recall_score(y_test, y_pred),      # KEY metric for churn
        'F1-Score':  f1_score(y_test, y_pred),
    }
    print(f"\n  [{name}]")
    print(f"    Accuracy  : {metrics['Accuracy']:.4f}")
    print(f"    Precision : {metrics['Precision']:.4f}")
    print(f"    Recall    : {metrics['Recall']:.4f}  (key for churn)")
    print(f"    F1-Score  : {metrics['F1-Score']:.4f}")
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred, target_names=['Retained', 'Churned'])}")
    return metrics, y_pred


def plot_confusion_matrices(models_preds, y_test):
    fig, axes = plt.subplots(1, len(models_preds), figsize=(6 * len(models_preds), 5))
    if len(models_preds) == 1:
        axes = [axes]
    for ax, (name, y_pred) in zip(axes, models_preds):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Retained', 'Churned'],
                    yticklabels=['Retained', 'Churned'])
        ax.set_title(f'Confusion Matrix\n{name}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig("reports/confusion_matrices.png", dpi=150)
    plt.close()
    print("  Saved: reports/confusion_matrices.png")


def plot_model_comparison(results):
    df = pd.DataFrame(results).set_index('Model')
    df.plot(kind='bar', figsize=(9, 5), edgecolor='black')
    plt.title('Model Performance Comparison')
    plt.ylabel('Score')
    plt.xticks(rotation=0)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig("reports/model_comparison.png", dpi=150)
    plt.close()
    print("  Saved: reports/model_comparison.png")


def plot_feature_importance(rf_model):
    importance = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS)
    importance = importance.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    importance.plot(kind='barh', color='#FF9800', edgecolor='black', ax=ax)
    ax.set_title('Random Forest – Feature Importance')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig("reports/feature_importance.png", dpi=150)
    plt.close()
    print("  Saved: reports/feature_importance.png")


def train():
    print("\n--- Model Training ---")
    X, y = load_features()
    print(f"  Features : {X.shape[1]}, Samples: {X.shape[0]}")
    print(f"  Churn rate in dataset: {y.mean():.2%}")

    # Train / Test split (80 / 20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # Scale features (important for Logistic Regression)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Model 1: Logistic Regression (baseline) ───────────────────────────────
    print("\nTraining Logistic Regression ...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_sc, y_train)
    lr_metrics, lr_preds = evaluate("Logistic Regression", lr, X_test_sc, y_test)

    # ── Model 2: Random Forest (advanced) ─────────────────────────────────────
    print("\nTraining Random Forest ...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)     # tree-based models don't need scaling
    rf_metrics, rf_preds = evaluate("Random Forest", rf, X_test, y_test)

    # ── Save models ───────────────────────────────────────────────────────────
    with open("models/logistic_regression.pkl", "wb") as f:
        pickle.dump({'model': lr, 'scaler': scaler}, f)
    with open("models/random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)
    print("\n  Models saved to models/")

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_confusion_matrices(
        [("Logistic Regression", lr_preds), ("Random Forest", rf_preds)],
        y_test
    )
    plot_model_comparison([lr_metrics, rf_metrics])
    plot_feature_importance(rf)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n--- Summary ---")
    best = max([lr_metrics, rf_metrics], key=lambda m: m['Recall'])
    print(f"  Best model by Recall: {best['Model']}  (Recall = {best['Recall']:.4f})")
    print("  Note: Recall is prioritised — missing a churner costs more than a false alarm.")

    return lr, rf, scaler


if __name__ == "__main__":
    train()
