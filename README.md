# 🛡️ AI-powered — Tax Compliance Monitoring System

An AI-powered platform for detecting tax fraud, predicting audit risks, and enabling data-driven compliance decisions across 500,000+ taxpayer records.

---

## 📁 Project Structure

```
tax_compliance/
│
├── generate_dataset.py     # Synthetic 500K taxpayer dataset generator
├── train_models.py         # Full ML pipeline (RF + XGBoost + IsoForest + KMeans)
├── pyspark_analytics.py    # PySpark distributed analytics
├── app.py                  # Streamlit dashboard (main application)
├── requirements.txt        # Python dependencies
│
├── data/
│   ├── taxpayer_data.parquet        # Raw 500K records
│   ├── taxpayer_scored.parquet      # Scored with ML predictions
│   ├── taxpayer_sample_50k.csv      # 50K sample for inspection
│   ├── audit_queue.csv              # Top priority audit cases
│   ├── feature_importance.csv       # Model feature importances
│   ├── pca_sample.parquet           # PCA 2D projection sample
│   └── spark_output/                # PySpark aggregation outputs
│       ├── yearly_summary.csv
│       ├── state_summary.csv
│       ├── sector_summary.csv
│       └── high_risk_cases.csv
│
└── models/
    ├── random_forest.pkl     # Trained Random Forest
    ├── xgboost.pkl           # Trained XGBoost
    ├── isolation_forest.pkl  # Anomaly detector
    ├── kmeans.pkl            # K-Means segmentation
    ├── pca.pkl               # PCA transformer
    ├── scaler.pkl            # Feature scaler
    ├── iso_scaler.pkl        # Anomaly feature scaler
    ├── cluster_scaler.pkl    # Cluster feature scaler
    ├── le_type.pkl           # Label encoders
    ├── le_sector.pkl
    ├── le_state.pkl
    └── meta.pkl              # Model performance metadata
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the synthetic dataset
```bash
python generate_dataset.py
```
Generates ~500,000 synthetic taxpayer records with realistic fraud signals.

### 3. Train ML models
```bash
python train_models.py
```
Trains Random Forest + XGBoost ensemble, Isolation Forest anomaly detector, and K-Means clustering.

### 4. (Optional) Run PySpark analytics
```bash
python pyspark_analytics.py
```

### 5. Launch the dashboard
```bash
streamlit run app.py
```

---

## 📊 Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| `taxpayer_id` | str | Unique ID (TXP00000001 format) |
| `taxpayer_type` | str | Individual / Small Business / Corporation / Partnership / Trust |
| `state` | str | US state (30 states) |
| `sector` | str | Industry sector (14 categories) |
| `filing_year` | int | 2019–2023 |
| `reported_income` | float | Self-reported gross income |
| `actual_income` | float | Estimated true income (includes under-reporting) |
| `deductions` | float | Total claimed deductions |
| `taxable_income` | float | Income after deductions |
| `tax_liability` | float | Calculated tax owed |
| `tax_paid` | float | Actual tax remitted |
| `tax_gap` | float | Unpaid tax (liability − paid) |
| `effective_tax_rate` | float | tax_liability / reported_income |
| `deduction_to_income_ratio` | float | Key fraud signal |
| `has_foreign_transactions` | int | Foreign activity flag |
| `foreign_transaction_amount` | float | Foreign transaction value |
| `income_variance` | float | Discrepancy between actual and reported |
| `deduction_zscore` | float | Sector-normalised deduction anomaly |
| `income_zscore` | float | Type-normalised income anomaly |
| `prior_audits` | int | Historical audit count |
| `prior_penalties` | int | Historical penalty count |
| `late_filing` | int | Late filing flag |
| `amended_returns` | int | Number of amendments |
| `risk_score` | float | Ground-truth composite risk (0–1) |
| `audit_required` | int | Binary label for supervised learning |
| `ml_risk_score` | float | Ensemble model prediction |
| `ml_audit_flag` | int | Model-predicted audit flag |
| `anomaly_score` | float | Isolation Forest anomaly score |
| `is_anomaly` | int | Anomaly detection flag |
| `cluster` | int | K-Means cluster (0–4) |
| `potential_recovery` | float | Estimated recoverable tax |

---

## 🤖 Model Performance

| Model | AUC-ROC |
|-------|---------|
| Random Forest | ~0.957 |
| XGBoost | ~0.962 |
| **Ensemble (40/60)** | **~0.962** |

---

## 🏗️ Architecture

```
Raw Data (500K)
     │
     ▼
Feature Engineering ──▶ 27 engineered features
     │
     ├──▶ Supervised Learning (RF + XGBoost) ──▶ Risk Score + Audit Flag
     │
     ├──▶ Isolation Forest ──▶ Anomaly Score + Flag
     │
     ├──▶ K-Means (k=5) ──▶ Taxpayer Segments
     │
     └──▶ PySpark ──▶ Distributed Aggregations
                              │
                              ▼
                    Streamlit Dashboard
                    (7 analytical views)
```

---

## 📱 Dashboard Pages

1. **Executive Dashboard** — KPIs, revenue trends, sector overview
2. **AI Risk Scoring** — Model predictions, risk band analysis
3. **Anomaly Detection** — Isolation Forest results, outlier maps
4. **Audit Queue** — Prioritised investigation list with recovery estimates
5. **Cluster Analysis** — Taxpayer segmentation with PCA projection
6. **Feature Insights** — Feature importance, model interpretability
7. **Taxpayer Lookup** — Individual record deep-dive with risk gauge

---

## ⚠️ Disclaimer

This system uses **synthetic data only**. All taxpayer IDs, names, and financial figures are computationally generated and do not represent any real individual or organisation.
