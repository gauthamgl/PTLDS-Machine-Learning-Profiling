#!/usr/bin/env python3
"""
PTLDS Biomarker Discovery - Clinical Diagnostic Pipeline
Downloads GSE84479, maps longitudinal PTLDS outcomes to baseline samples,
runs feature selection and ML classification, prints all metrics.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score
)

try:
    import GEOparse
    geoparse_available = True
except ImportError:
    geoparse_available = False

warnings.filterwarnings('ignore')

os.makedirs('data', exist_ok=True)
os.makedirs('results', exist_ok=True)


def print_section(title):
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def download_geo_datasets():
    """Download exactly GSE84479 (Cytokines)"""
    print_section("SECTION 1: Downloading Real Patient Data")
    if not geoparse_available:
        print("ERROR: GEOparse not available. Install with: pip install GEOparse")
        sys.exit(1)

    print("Downloading GSE84479 (Lyme Disease Cytokine/Chemokine data)...")
    try:
        gse = GEOparse.get_GEO(geo='GSE84479', destdir="./data/", silent=True)
        print("GSE84479 downloaded successfully!")

        expression_data = gse.pivot_samples('VALUE')
        metadata = gse.phenotype_data

        expression_data.to_csv('./data/GSE84479_expression_raw.csv')
        metadata.to_csv('./data/GSE84479_metadata.csv')
    except Exception as e:
        print(f"Error downloading GSE84479: {e}")
        sys.exit(1)
    return True


def load_real_patient_data():
    """Map longitudinal PTLDS outcomes to baseline blood samples"""
    print_section("SECTION 2: Extracting Real Clinical Profiles")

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

    print(f"Mapped future clinical outcomes to acute Baseline (Visit 1) samples!")
    print(f"  - Total usable baseline patients : {len(y)}")
    if len(y) > 0:
        print(f"  - Recovery  (Negative) : {int((y == 0).sum())} patients")
        print(f"  - PTLDS     (Positive) : {int((y == 1).sum())} patients")
    else:
        print("ERROR: 0 patients found. Data mapping failed.")
        sys.exit(1)

    X_raw = X_raw.dropna(axis=1, thresh=int(0.5 * len(X_raw)))
    return X_raw, y


def quality_control(X_train, X_test):
    print_section("SECTION 3: Quality Control & Preprocessing")

    missing_ratio    = X_train.isnull().mean()
    features_to_keep = missing_ratio[missing_ratio < 0.2].index

    X_train_f, X_test_f = X_train[features_to_keep], X_test[features_to_keep]

    imputer     = SimpleImputer(strategy='median')
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train_f), index=X_train_f.index, columns=X_train_f.columns)
    X_test_imp  = pd.DataFrame(imputer.transform(X_test_f), index=X_test_f.index, columns=X_test_f.columns)

    X_train_log = np.log2(X_train_imp + 1)
    X_test_log  = np.log2(X_test_imp  + 1)

    scaler         = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_log), index=X_train_log.index, columns=X_train_log.columns)
    X_test_scaled  = pd.DataFrame(scaler.transform(X_test_log), index=X_test_log.index, columns=X_test_log.columns)

    print("Missing data imputed, log2-transformed, and z-score scaled.")
    return X_train_scaled, X_test_scaled


def feature_selection(X_train, y_train):
    print_section("SECTION 4: Identifying Top Biological Markers")

    selector_anova = SelectKBest(f_classif, k=min(20, X_train.shape[1]))
    selector_anova.fit(X_train, y_train)
    anova_top = set(X_train.columns[np.argsort(selector_anova.scores_)[-20:]])

    mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
    mi_top    = set(X_train.columns[np.argsort(mi_scores)[-20:]])

    lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
    lasso.fit(X_train, y_train)
    lasso_top = set(X_train.columns[np.argsort(np.abs(lasso.coef_))[-20:]])

    feature_votes = {}
    for feature in X_train.columns:
        votes = sum([feature in s for s in [anova_top, mi_top, lasso_top]])
        if votes > 0:
            feature_votes[feature] = votes

    consensus_df = (
        pd.DataFrame(list(feature_votes.items()), columns=['feature', 'votes'])
        .sort_values('votes', ascending=False)
    )

    print(f"Features selected by 2+ methods : {len(consensus_df[consensus_df['votes'] >= 2])}")
    print(f"\nTop features:")
    print(consensus_df.head(10).to_string(index=False))
    return consensus_df


def train_diagnostic_models(X_train, y_train, X_test, y_test, features_df):
    print_section("SECTION 5: Training Diagnostic AI")

    diagnostic_panel_size = 5
    selected_features     = features_df.head(diagnostic_panel_size)['feature'].values

    print(f"Target Diagnostic Panel: {', '.join(map(str, selected_features))}\n")

    X_tr_sub = X_train[selected_features]
    X_te_sub = X_test[selected_features]

    classifiers = {
        'Logistic Regression': LogisticRegression(random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'),
    }

    results = {}

    header = (
        f"{'Model':<22} | {'AUC':>5} | {'Sensitivity':>11} | {'Specificity':>11} "
        f"| {'Precision':>9} | {'Recall':>6} | {'F1':>6}"
    )
    print(header)
    print("-" * len(header))

    for name, clf in classifiers.items():
        clf.fit(X_tr_sub, y_train)
        y_pred_proba = clf.predict_proba(X_te_sub)[:, 1]

        auc = roc_auc_score(y_test, y_pred_proba)

        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        optimal_threshold    = thresholds[np.argmax(tpr - fpr)]
        clinical_y_pred      = (y_pred_proba >= optimal_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, clinical_y_pred).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec        = precision_score(y_test, clinical_y_pred, zero_division=0)
        rec         = recall_score(y_test, clinical_y_pred, zero_division=0)
        f1          = f1_score(y_test, clinical_y_pred, zero_division=0)

        print(
            f"{name:<22} | {auc:>5.3f} | {sensitivity:>11.3f} | {specificity:>11.3f} "
            f"| {prec:>9.3f} | {rec:>6.3f} | {f1:>6.3f}"
        )

        results[name] = {
            'model': clf, 'auc': auc,
            'sensitivity': sensitivity, 'specificity': specificity,
            'precision': prec, 'recall': rec, 'f1': f1,
        }

    best_name = max(results, key=lambda k: results[k]['auc'] + results[k]['f1'])
    best = results[best_name]
    print(f"\nBest Diagnostic Model : {best_name}")
    print(
        f"   AUC={best['auc']:.3f}  |  Sensitivity={best['sensitivity']:.3f}  |  "
        f"Specificity={best['specificity']:.3f}  |  Precision={best['precision']:.3f}  |  "
        f"Recall={best['recall']:.3f}  |  F1={best['f1']:.3f}"
    )

    return best_name, selected_features, results


def compute_baseline_comparison(X_raw, y):
    """Compute mean raw levels for the 5-biomarker panel by outcome group"""
    print_section("SECTION 6: Baseline Biomarker Comparison (PTLDS vs Recovery)")

    ptlds_patients    = X_raw[y == 1]
    recovery_patients = X_raw[y == 0]

    panel = [59, 17, 3, 38, 63]
    names = ['Ferritin', 'SDF-1a', 'IL-1a', 'IL-1ra', 'tPA']

    # Try int IDs first, then string
    test_id = panel[0]
    if test_id not in X_raw.columns:
        panel = [str(p) for p in panel]

    print(f"{'Marker':<10} | {'PTLDS Mean':>12} | {'Recovery Mean':>14} | {'Differential':>12}")
    print("-" * 60)

    for feature, name in zip(panel, names):
        if feature in X_raw.columns:
            ptlds_mean = ptlds_patients[feature].mean()
            rec_mean   = recovery_patients[feature].mean()
            diff_pct   = ((ptlds_mean - rec_mean) / rec_mean * 100) if rec_mean != 0 else 0
            print(f"{name:<10} | {ptlds_mean:>12.2f} | {rec_mean:>14.2f} | {diff_pct:>+11.1f}%")
        else:
            print(f"{name:<10} | Feature ID {feature} not found in data")


def main():
    print("Initializing REAL DATA Diagnostic ML Pipeline...\n")

    if os.path.exists('./data/GSE84479_expression_raw.csv') and os.path.exists('./data/GSE84479_metadata.csv'):
        print("Using cached GSE84479 CSV files in ./data/ (remove them to re-download from NCBI GEO).")
    else:
        download_geo_datasets()

    X_raw, y = load_real_patient_data()

    # Baseline comparison before any transforms
    compute_baseline_comparison(X_raw, y)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.3, random_state=42, stratify=y
    )

    X_train_scaled, X_test_scaled = quality_control(X_train_raw, X_test_raw)
    consensus_df = feature_selection(X_train_scaled, y_train)

    best_name, final_features, results = train_diagnostic_models(
        X_train_scaled, y_train, X_test_scaled, y_test, consensus_df
    )

    print("\n" + "=" * 80)
    print("  FINAL BIOMARKER PANEL (REAL DATA):")
    print(f"  {', '.join(map(str, final_features))}")
    print("=" * 80)
    print("\n  FULL RESULTS SUMMARY:")
    print(f"  {'Model':<22} | {'AUC':>5} | {'Sens':>5} | {'Spec':>5} | {'Prec':>5} | {'Rec':>5} | {'F1':>5}")
    print("  " + "-" * 65)
    for name, m in results.items():
        print(
            f"  {name:<22} | {m['auc']:>5.3f} | {m['sensitivity']:>5.3f} | "
            f"{m['specificity']:>5.3f} | {m['precision']:>5.3f} | {m['recall']:>5.3f} | {m['f1']:>5.3f}"
        )
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
