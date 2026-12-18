#!/usr/bin/env python3
"""
PTLDS BRI (Blunted Response Index) Single-Feature Model
=======================================================
This script calculates the Blunted Response Index (BRI) for each patient
using the raw biomarker values, and then trains a Logistic Regression
model using ONLY the 1-dimensional BRI score as the input feature.

BRI = (Ferritin + IL-1ra) / (IL-1a + tPA + SDF-1a)
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score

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
    """
    Calculate the Blunted Response Index (BRI)
    Numerator: Ferritin (59) + IL-1ra (38)
    Denominator: IL-1a (3) + tPA (63) + SDF-1a (17)
    """
    # Use strings to access columns
    ferritin = X['59'].fillna(X['59'].median())
    il1ra    = X['38'].fillna(X['38'].median())
    il1a     = X['3'].fillna(X['3'].median())
    tpa      = X['63'].fillna(X['63'].median())
    sdf1a    = X['17'].fillna(X['17'].median())
    
    numerator = ferritin + il1ra
    denominator = il1a + tpa + sdf1a
    
    # Avoid division by zero
    denominator = denominator.replace(0, 0.001)
    
    bri = numerator / denominator
    return pd.DataFrame({'BRI': bri})

def main():
    print("=" * 80)
    print("  TRAINING ML MODEL ON BLUNTED RESPONSE INDEX (BRI) ALONE")
    print("=" * 80)
    
    X_raw, y = load_data()
    print(f"Loaded {len(y)} patients ({int((y==0).sum())} Recovery, {int((y==1).sum())} PTLDS)")
    
    # 1. Calculate BRI for all patients
    X_bri = calculate_bri(X_raw)
    
    print(f"\nAverage BRI for Recovery: {X_bri[y==0]['BRI'].mean():.2f}")
    print(f"Average BRI for PTLDS:    {X_bri[y==1]['BRI'].mean():.2f}")
    print("-" * 40)
    
    # 2. Setup 5-Fold Stratified CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    model = LogisticRegression(class_weight='balanced', random_state=42)
    
    fold_aucs = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_bri, y)):
        X_tr = X_bri.iloc[train_idx]
        X_te = X_bri.iloc[test_idx]
        y_tr = y.iloc[train_idx]
        y_te = y.iloc[test_idx]
        
        # We must scale the BRI feature so the Logistic Regression model can learn easily
        # We take log2(BRI) first because ratio distributions are heavily skewed
        X_tr_log = np.log2(X_tr + 1)
        X_te_log = np.log2(X_te + 1)
        
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_log)
        X_te_scaled = scaler.transform(X_te_log)
        
        model.fit(X_tr_scaled, y_tr)
        
        # Predict Probabilities
        y_proba = model.predict_proba(X_te_scaled)[:, 1]
        
        try:
            auc = roc_auc_score(y_te, y_proba)
            fold_aucs.append(auc)
        except:
            pass # fold had only 1 class
            
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    
    print(f"\n1D Logistic Regression Model (Feature = BRI Only)")
    print(f"Mean CV AUC: {mean_auc:.3f} ± {std_auc:.3f}")
    print(f"Fold AUCs:   {', '.join([f'{a:.3f}' for a in fold_aucs])}")
    
    print("\n" + "=" * 80)
    print("  CONCLUSION")
    print("=" * 80)
    if mean_auc > 0.70:
        print("  SUCCESS: The BRI score alone is highly predictive of PTLDS.")
        print("  This means we can compress the 5 biomarker readings into a single")
        print("  clinical index number and achieve diagnostic performance on par")
        print("  with the complex multidimensional model.")
    else:
        print("  The 1D BRI score is less predictive than the full 5-dimensional model.")
        print("  The model needs the individual independent weights of the 5 biomarkers.")

if __name__ == "__main__":
    main()
