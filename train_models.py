"""
AI Tax Compliance — ML Pipeline (Updated)
Adds test accuracy, AUC, loss metrics, and model comparison plots.
"""

import os, warnings, joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    accuracy_score, log_loss
)
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

print("=" * 55)
print("  AI Tax Compliance — ML Pipeline")
print("=" * 55)
print("\n[1] Loading dataset...")

df = pd.read_parquet("data/taxpayer_data.parquet")
print(f"Loaded {len(df):,} records | {df['audit_required'].mean():.1%} audit rate")

# Feature Engineering
df['tax_efficiency'] = df['tax_paid'] / (df['tax_liability'] + 1)
df['income_to_deduction'] = df['reported_income'] / (df['deductions'] + 1)
df['foreign_income_ratio'] = df['foreign_transaction_amount'] / (df['reported_income'] + 1)
df['expense_income_ratio'] = df['business_expenses'] / (df['reported_income'] + 1)
df['audit_penalty_score'] = df['prior_audits'] * 2 + df['prior_penalties']

le_type, le_sector, le_state = LabelEncoder(), LabelEncoder(), LabelEncoder()
df['taxpayer_type_enc'] = le_type.fit_transform(df['taxpayer_type'])
df['sector_enc'] = le_sector.fit_transform(df['sector'])
df['state_enc'] = le_state.fit_transform(df['state'])

FEATURES = [
    'reported_income','deductions','taxable_income','tax_liability','tax_paid','tax_gap',
    'effective_tax_rate','deduction_to_income_ratio','business_expenses','has_foreign_transactions',
    'foreign_transaction_amount','income_variance','deduction_zscore','income_zscore',
    'prior_audits','prior_penalties','late_filing','amended_returns','tax_efficiency',
    'income_to_deduction','foreign_income_ratio','expense_income_ratio','audit_penalty_score',
    'taxpayer_type_enc','sector_enc','state_enc','filing_year'
]
TARGET = 'audit_required'

X = df[FEATURES]
y = df[TARGET]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Random Forest
print("\n[2] Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_leaf=5,
    class_weight='balanced', random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
rf_proba = rf.predict_proba(X_test)[:,1]
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_proba)
rf_loss = log_loss(y_test, rf_proba)
print(f"RF Accuracy: {rf_acc:.4f} | AUC: {rf_auc:.4f} | Loss: {rf_loss:.4f}")

# XGBoost
print("\n[3] Training XGBoost...")
scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=300, max_depth=8, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric='logloss', random_state=42,
    n_jobs=-1, verbosity=0
)
xgb.fit(X_train, y_train)
xgb_proba = xgb.predict_proba(X_test)[:,1]
xgb_pred = xgb.predict(X_test)
xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_auc = roc_auc_score(y_test, xgb_proba)
xgb_loss = log_loss(y_test, xgb_proba)
print(f"XGB Accuracy: {xgb_acc:.4f} | AUC: {xgb_auc:.4f} | Loss: {xgb_loss:.4f}")

# Ensemble
print("\n[4] Building Ensemble...")
ens_proba = 0.4 * rf_proba + 0.6 * xgb_proba
ens_pred = (ens_proba >= 0.5).astype(int)
ens_acc = accuracy_score(y_test, ens_pred)
ens_auc = roc_auc_score(y_test, ens_proba)
ens_loss = log_loss(y_test, ens_proba)
print(f"ENS Accuracy: {ens_acc:.4f} | AUC: {ens_auc:.4f} | Loss: {ens_loss:.4f}")
print(classification_report(y_test, ens_pred))

# Comparison Plot
models = ['Random Forest', 'XGBoost', 'Ensemble']
accs = [rf_acc, xgb_acc, ens_acc]
aucs = [rf_auc, xgb_auc, ens_auc]
losses = [rf_loss, xgb_loss, ens_loss]

fig, ax = plt.subplots(1,3, figsize=(18,5))
ax[0].bar(models, accs)
ax[0].set_title('Accuracy Comparison')
ax[1].bar(models, aucs)
ax[1].set_title('AUC Comparison')
ax[2].bar(models, losses)
ax[2].set_title('Loss Comparison')
plt.tight_layout()
plt.show()

print("\n✅ Pipeline Complete!")