#!/usr/bin/env python3
"""
PTLDS Combined Model: 5 Biomarkers + BRI
========================================
This script trains machine learning models on a 6-dimensional feature space:
the 5 individual consensus biomarkers PLUS the calculated Blunted Response Index (BRI).

This tests whether explicitly providing the non-linear interaction term (the ratio)
to the model improves its predictive accuracy over using just the 5 raw features.
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

def load_data():
    """Load GSE84479 and map PTLDS outcomes to baseline."""
    cytokine_data = pd.read_csv('./data/GSE84479_expression_raw.csv', index_col=0)
    metadata = pd.read_csv('./data/GSE84479_metadata.csv', index_col=0)

    subject_col = 'characteristics_ch1.0.subject id'
    visit_col   = 'characteristics_ch1.1.visit number (1 = baseline)'
    status_col  = 'characteristics_ch1.8.ptlds status [ptlds status  0 = returned to health, 1 = symptoms only, 2 = ptlds]'

    metadata[subject_col] = metadata[subject_col].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    metadata[visit_col]   = metadata[visit_col].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    metadata[status_col]  = metadata[status_col].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()

    patient_outcomes = {}
    for idx, row in metadata.iterrows():
        subj   = row[subject_col]
        status = row[status_col]
        if status == '0':
            patient_outcomes[subj] = 0
        elif status == '2':
            patient_outcomes[subj] = 1

    baseline_meta = metadata[
        (metadata[visit_col] == '1') &
        (metadata[subject_col].isin(patient_outcomes.keys()))
    ]

    common_samples = cytokine_data.columns.intersection(baseline_meta.index)
    baseline_meta  = baseline_meta.loc[common_samples]

    X_raw = cytokine_data[common_samples].T
    y     = baseline_meta[subject_col].map(patient_outcomes)
    X_raw.columns = [str(c) for c in X_raw.columns]

    return X_raw, y


def calculate_bri(X):
    """Calculate the Blunted Response Index (BRI)"""
    ferritin = X['59'].fillna(X['59'].median())
    il1ra    = X['38'].fillna(X['38'].median())
    il1a     = X['3'].fillna(X['3'].median())
    tpa      = X['63'].fillna(X['63'].median())
    sdf1a    = X['17'].fillna(X['17'].median())
    
    numerator = ferritin + il1ra
    denominator = il1a + tpa + sdf1a
    denominator = denominator.replace(0, 0.001)
    
    bri = numerator / denominator
    return pd.DataFrame({'BRI': bri})


def run_cv(model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs = []
    
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        
        if len(y_te.unique()) < 2:
            continue
            
        # Log2 Transform & Scale
        X_tr_log = np.log2(X_tr + 1)
        X_te_log = np.log2(X_te + 1)
        
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_log)
        X_te_scaled = scaler.transform(X_te_log)
        
        model.fit(X_tr_scaled, y_tr)
        y_proba = model.predict_proba(X_te_scaled)[:, 1]
        
        fold_aucs.append(roc_auc_score(y_te, y_proba))
        
    return fold_aucs


def main():
    print("=" * 80)
    print("  TRAINING ML MODEL ON 5 FEATURES + BRI (6D SPACE)")
    print("=" * 80)
    
    X_raw, y = load_data()
    
    panel_features = ['59', '17', '3', '38', '63']
    X_5 = X_raw[panel_features]
    X_bri = calculate_bri(X_raw)
    
    X_combined = pd.concat([X_5, X_bri], axis=1)
    
    models = {
        'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    }
    
    print(f"\nEvaluating models on 6 Features (5 Biomarkers + 1 BRI)...\n")
    print(f"{'Model':<25} | {'Mean AUC':>8} | {'±Std':>6} | Fold AUCs")
    print("-" * 75)
    
    for name, model in models.items():
        aucs = run_cv(model, X_combined, y)
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        fold_str = ', '.join([f"{a:.3f}" for a in aucs])
        
        print(f"{name:<25} | {mean_auc:>8.3f} | ±{std_auc:>5.3f} | {fold_str}")
        
    print("\n" + "=" * 80)
    print("  HISTORICAL BENCHMARK (For Comparison)")
    print("=" * 80)
    print("  5-Feature Model (No BRI):   AUC 0.771")
    print("  1-Feature Model (BRI Only): AUC 0.712")


if __name__ == "__main__":
    main()
