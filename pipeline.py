"""
Healthcare Fraud Detection System
Author: Ben Kennedy
Background: MS1 Medical Education + 6+ Years Commercial Property Insurance Adjuster
Portfolio Project: ML Engineering for Healthcare AI Roles

This pipeline demonstrates:
- Insurance fraud detection expertise applied to healthcare
- Model interpretability for regulatory compliance
- Production-quality ML code
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, roc_curve, precision_recall_curve)
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ============================================================================
# 1. DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

def load_and_explore_data():
    """
    Load healthcare fraud data and perform initial exploration.
    
    Dataset source: Kaggle Healthcare Provider Fraud Detection
    https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis
    
    Note: Download and place files in ./data/ directory:
    - Train_Beneficiarydata.csv
    - Train_Inpatientdata.csv  
    - Train_Outpatientdata.csv
    - Train.csv (labels)
    """
    
    print("Loading datasets...")
    
    # Load beneficiary data
    beneficiary = pd.read_csv('data/Train_Beneficiarydata.csv')
    inpatient = pd.read_csv('data/Train_Inpatientdata.csv')
    outpatient = pd.read_csv('data/Train_Outpatientdata.csv')
    labels = pd.read_csv('data/Train.csv')
    
    print(f"Beneficiary records: {len(beneficiary)}")
    print(f"Inpatient claims: {len(inpatient)}")
    print(f"Outpatient claims: {len(outpatient)}")
    print(f"Provider labels: {len(labels)}")
    print(f"\nFraud distribution:\n{labels['PotentialFraud'].value_counts()}")
    
    return beneficiary, inpatient, outpatient, labels


# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

def engineer_features(beneficiary, inpatient, outpatient, labels):
    """
    Create fraud-relevant features based on domain knowledge.
    
    Key fraud indicators in healthcare:
    - Billing patterns (volume, amounts, outliers)
    - Diagnosis/procedure combinations
    - Patient demographics anomalies
    - Geographic clustering
    - Time-based patterns
    """
    
    print("\nEngineering features...")
    
    # Combine inpatient and outpatient
    inpatient['ClaimType'] = 'Inpatient'
    outpatient['ClaimType'] = 'Outpatient'
    
    # Standardize column names
    claims = pd.concat([inpatient, outpatient], ignore_index=True)
    
    # Convert dates
    date_cols = ['ClaimStartDt', 'ClaimEndDt', 'AdmissionDt', 'DischargeDt']
    for col in date_cols:
        if col in claims.columns:
            claims[col] = pd.to_datetime(claims[col], errors='coerce')
    
    # ==========================
    # PROVIDER-LEVEL AGGREGATIONS
    # ==========================
    
    provider_features = claims.groupby('Provider').agg({
        'ClaimID': 'count',  # Total claims
        'InscClaimAmtReimbursed': ['sum', 'mean', 'std', 'max'],
        'DeductibleAmtPaid': ['sum', 'mean'],
        'BeneID': 'nunique',  # Unique patients
        'ClaimType': lambda x: (x == 'Inpatient').sum(),  # Inpatient count
        'AttendingPhysician': 'nunique',
        'OperatingPhysician': 'nunique',
        'OtherPhysician': 'nunique'
    }).reset_index()
    
    # Flatten column names
    provider_features.columns = ['_'.join(col).strip('_') for col in provider_features.columns]
    provider_features.rename(columns={'Provider_': 'Provider'}, inplace=True)
    
    # ==========================
    # FRAUD INDICATORS
    # ==========================
    
    # Claims per patient (high volume per patient = potential upcoding)
    provider_features['ClaimsPerPatient'] = (
        provider_features['ClaimID_count'] / provider_features['BeneID_nunique']
    )
    
    # Average reimbursement per claim (outliers = potential fraud)
    provider_features['AvgReimbursementPerClaim'] = (
        provider_features['InscClaimAmtReimbursed_sum'] / provider_features['ClaimID_count']
    )
    
    # Inpatient ratio (unusual mix of services)
    provider_features['InpatientRatio'] = (
        provider_features['ClaimType_<lambda>'] / provider_features['ClaimID_count']
    )
    
    # Physician diversity (single provider using many physicians = suspicious)
    provider_features['TotalUniquePhysicians'] = (
        provider_features['AttendingPhysician_nunique'] +
        provider_features['OperatingPhysician_nunique'] +
        provider_features['OtherPhysician_nunique']
    )
    
    # ==========================
    # BENEFICIARY FEATURES
    # ==========================
    
    # Age calculation (from DOB)
    beneficiary['DOB'] = pd.to_datetime(beneficiary['DOB'], errors='coerce')
    beneficiary['Age'] = 2009 - beneficiary['DOB'].dt.year  # Dataset from 2009
    
    # Chronic conditions count
    chronic_cols = ['ChronicCond_Alzheimer', 'ChronicCond_Heartfailure', 
                   'ChronicCond_KidneyDisease', 'ChronicCond_Cancer',
                   'ChronicCond_ObstrPulmonary', 'ChronicCond_Depression',
                   'ChronicCond_Diabetes', 'ChronicCond_IschemicHeart',
                   'ChronicCond_Osteoporasis', 'ChronicCond_rheumatoidarthritis',
                   'ChronicCond_stroke']
    
    beneficiary['ChronicConditionCount'] = beneficiary[chronic_cols].sum(axis=1)
    
    # Provider-beneficiary aggregations
    claims_with_beneficiary = claims.merge(
        beneficiary[['BeneID', 'Age', 'ChronicConditionCount', 'Gender']], 
        on='BeneID', 
        how='left'
    )
    
    provider_patient_features = claims_with_beneficiary.groupby('Provider').agg({
        'Age': ['mean', 'std'],
        'ChronicConditionCount': ['mean', 'sum'],
        'Gender': lambda x: (x == 1).sum() / len(x)  # Male ratio
    }).reset_index()
    
    provider_patient_features.columns = ['_'.join(col).strip('_') for col in provider_patient_features.columns]
    provider_patient_features.rename(columns={'Provider_': 'Provider'}, inplace=True)
    
    # ==========================
    # MERGE ALL FEATURES
    # ==========================
    
    features = provider_features.merge(provider_patient_features, on='Provider', how='left')
    features = features.merge(labels, on='Provider', how='left')
    
    # Convert fraud label to binary
    features['Fraud'] = (features['PotentialFraud'] == 'Yes').astype(int)
    
    # Clean column names for XGBoost (remove special characters)
    features.columns = features.columns.str.replace('[', '_', regex=False)
    features.columns = features.columns.str.replace(']', '_', regex=False)
    features.columns = features.columns.str.replace('<', '_', regex=False)
    features.columns = features.columns.str.replace('>', '_', regex=False)
    
    print(f"Feature matrix shape: {features.shape}")
    print(f"Fraud rate: {features['Fraud'].mean():.2%}")
    
    return features


# ============================================================================
# 3. MODEL TRAINING
# ============================================================================

def prepare_data(features):
    """Prepare train/test splits with proper scaling."""
    
    # Select features (exclude ID columns and target)
    feature_cols = [col for col in features.columns 
                   if col not in ['Provider', 'PotentialFraud', 'Fraud']]
    
    X = features[feature_cols]
    y = features['Fraud']
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler, feature_cols


def train_models(X_train, y_train, X_train_scaled):
    """Train multiple models for comparison."""
    
    print("\nTraining models...")
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, eval_metric='logloss')
    }
    
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Use scaled data for logistic regression, raw for tree-based
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
        else:
            model.fit(X_train, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train if name != 'Logistic Regression' else X_train_scaled, 
                                    y_train, cv=5, scoring='roc_auc')
        print(f"CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        trained_models[name] = model
    
    return trained_models


# ============================================================================
# 4. MODEL EVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test, model_name, X_test_scaled=None):
    """Comprehensive model evaluation."""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING: {model_name}")
    print('='*60)
    
    # Use appropriate data
    X_eval = X_test_scaled if model_name == 'Logistic Regression' and X_test_scaled is not None else X_test
    
    # Predictions
    y_pred = model.predict(X_eval)
    y_pred_proba = model.predict_proba(X_eval)[:, 1]
    
    # Metrics
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return y_pred, y_pred_proba, roc_auc


def plot_model_comparison(models, X_test, y_test, X_test_scaled):
    """Plot ROC curves for all models."""
    
    plt.figure(figsize=(10, 6))
    
    for name, model in models.items():
        X_eval = X_test_scaled if name == 'Logistic Regression' else X_test
        y_pred_proba = model.predict_proba(X_eval)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Model Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('model_comparison_roc.png', dpi=300)
    print("\nROC comparison saved to 'model_comparison_roc.png'")


# ============================================================================
# 5. MODEL INTERPRETABILITY (SHAP)
# ============================================================================

def explain_predictions(model, X_test, feature_names, model_name):
    """Generate SHAP explanations for model interpretability."""
    
    print(f"\nGenerating SHAP explanations for {model_name}...")
    
    # Create SHAP explainer
    if model_name == 'Logistic Regression':
        explainer = shap.LinearExplainer(model, X_test)
        shap_values = explainer.shap_values(X_test)
    else:
        # Tree-based models
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
    
    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(f'shap_summary_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    print(f"SHAP summary saved to 'shap_summary_{model_name.replace(' ', '_')}.png'")
    plt.close()
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': np.abs(shap_values).mean(axis=0)
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10))
    
    return explainer, shap_values, feature_importance


# ============================================================================
# 6. SAVE ARTIFACTS
# ============================================================================

def save_model_artifacts(model, scaler, feature_cols, feature_importance, model_name='best_model'):
    """Save trained model and preprocessing objects."""
    
    print("\nSaving model artifacts...")
    
    artifacts = {
        'model': model,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'feature_importance': feature_importance
    }
    
    joblib.dump(artifacts, f'{model_name}_artifacts.pkl')
    print(f"Model artifacts saved to '{model_name}_artifacts.pkl'")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("="*60)
    print("HEALTHCARE FRAUD DETECTION PIPELINE")
    print("="*60)
    
    # 1. Load data
    beneficiary, inpatient, outpatient, labels = load_and_explore_data()
    
    # 2. Feature engineering
    features = engineer_features(beneficiary, inpatient, outpatient, labels)
    
    # 3. Prepare data
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler, feature_cols = prepare_data(features)
    
    # 4. Train models
    trained_models = train_models(X_train, y_train, X_train_scaled)
    
    # 5. Evaluate models
    results = {}
    for name, model in trained_models.items():
        y_pred, y_pred_proba, roc_auc = evaluate_model(
            model, X_test, y_test, name, X_test_scaled if name == 'Logistic Regression' else None
        )
        results[name] = roc_auc
    
    # 6. Plot comparison
    plot_model_comparison(trained_models, X_test, y_test, X_test_scaled)
    
    # 7. Select best model
    best_model_name = max(results, key=results.get)
    best_model = trained_models[best_model_name]
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_model_name} (ROC-AUC: {results[best_model_name]:.4f})")
    print('='*60)
    
    # 8. Generate interpretability
    X_test_for_shap = X_test_scaled if best_model_name == 'Logistic Regression' else X_test
    explainer, shap_values, feature_importance = explain_predictions(
        best_model, X_test_for_shap, feature_cols, best_model_name
    )
    
    # 9. Save artifacts
    save_model_artifacts(best_model, scaler, feature_cols, feature_importance, 'fraud_detector')
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review SHAP plots for feature interpretability")
    print("2. Run streamlit app: streamlit run app.py")
    print("3. Test with new provider data")