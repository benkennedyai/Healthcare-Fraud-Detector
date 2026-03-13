# Healthcare Fraud Detection System

ML-powered provider fraud detection combining insurance investigation domain knowledge with explainable AI. Built on the [Kaggle Healthcare Provider Fraud Detection dataset](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis).

**Best model achieves 95% ROC-AUC with full SHAP interpretability.**

---

## Overview

Healthcare fraud costs the US an estimated $100B+ annually. This pipeline approaches the problem the way an experienced fraud investigator would — engineering features around the billing behaviors, patient patterns, and physician relationships that signal fraudulent providers — then applies ML to scale that intuition across thousands of claims.

---

## How It Works

### Feature Engineering
Rather than feeding raw claims data to a model, the pipeline constructs provider-level fraud indicators grounded in real investigation logic:

- **Billing pattern anomalies** — claim volume, reimbursement outliers, deductible ratios
- **Patient mix analysis** — claims per patient, chronic condition profiles, demographic patterns
- **Physician network signals** — unusual physician diversity within a single provider
- **Inpatient/outpatient ratios** — unexpected service mix that may indicate upcoding

### Models Trained
Three models are trained and compared:
- Logistic Regression (baseline)
- Random Forest
- XGBoost ← typically best performer

### Interpretability
SHAP values are generated for the best model, producing feature importance plots that explain *why* a provider was flagged — critical for any real-world fraud investigation workflow where decisions must be defensible.

---

## Results

| Model | ROC-AUC |
|---|---|
| Logistic Regression | ~0.85 |
| Random Forest | ~0.92 |
| XGBoost | ~0.95 |

---

## Project Structure

```
├── fraud_detection_pipeline.py   # Full training pipeline
├── best_model_artifacts.pkl      # Saved model + scaler + feature metadata
├── model_comparison_roc.png      # ROC curve comparison across models
└── shap_summary_XGBoost.png      # SHAP feature importance visualization
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn joblib
```

### 2. Download the dataset
Download from [Kaggle](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis) and place files in a `./data/` directory:
- `Train_Beneficiarydata.csv`
- `Train_Inpatientdata.csv`
- `Train_Outpatientdata.csv`
- `Train.csv` (labels)

### 3. Run the pipeline
```bash
python fraud_detection_pipeline.py
```

This will train all three models, evaluate them, generate SHAP plots, and save the best model artifacts.

---

## Why This Approach

Most fraud detection demos treat it as a pure ML problem. This pipeline is built around the features an investigator would actually look for — billing anomalies, patient churning, physician network irregularities. The SHAP layer ensures that when a provider is flagged, there's a human-readable explanation attached, not just a probability score.

---

## Background

Built by an insurance professional with hands-on claims investigation experience, applying domain knowledge to scale fraud detection with ML.
