#!/usr/bin/env python3
"""
PTLDS Balanced Dataset Training Pipeline
==========================================
Trains models on a perfectly balanced subset of the data:
  10 PTLDS patients and 10 randomly selected Recovery patients.

This tests whether forcing a 1:1 class balance (instead of 1:5.4 imbalance)
improves classification performance on this extremely small dataset.
"""

import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.ensemble import (
    RandomForestClassifier, VotingClassifier, StackingClassifier,
    GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
)
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score
)

warnings.filterwarnings('ignore')


def print_section(title):
    print("\n" + "=" * 90)
    print(f"  {title}")
    print("=" * 90 + "\n")


# ─────────────────────────────────────────────────────────────────────
#  DATA LOADING & BALANCING
# ─────────────────────────────────────────────────────────────────────

def load_balanced_data():
    """Load GSE84479 and perfectly balance it (10 PTLDS vs 10 Recovery)."""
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

    X_raw = X_raw.dropna(axis=1, thresh=int(0.5 * len(X_raw)))

    # --- DOWN-SAMPLING TO 10 vs 10 ---
    ptlds_idx = y[y == 1].index.tolist()
    rec_idx = y[y == 0].index.tolist()
    
    # We have 10 PTLDS, let's randomly pick exactly 10 Recovery
    np.random.seed(42)
    rec_sampled = np.random.choice(rec_idx, size=len(ptlds_idx), replace=False).tolist()
    
    balanced_idx = ptlds_idx + rec_sampled
    
    X_balanced = X_raw.loc[balanced_idx]
    y_balanced = y.loc[balanced_idx]
    
    # Shuffle the dataset so classes aren't in contiguous blocks
    np.random.seed(42)
    shuffled_idx = np.random.permutation(X_balanced.index)
    X_balanced = X_balanced.loc[shuffled_idx]
    y_balanced = y_balanced.loc[shuffled_idx]
    
    return X_balanced, y_balanced


def select_consensus_features(X_train_scaled, y_train):
    """Original consensus feature selection: ANOVA + MI + LASSO, ≥2/3 vote."""
    k = min(20, X_train_scaled.shape[1])

    selector_anova = SelectKBest(f_classif, k=k)
    selector_anova.fit(X_train_scaled, y_train)
    anova_top = set(X_train_scaled.columns[np.argsort(selector_anova.scores_)[-20:]])

    mi_scores = mutual_info_classif(X_train_scaled, y_train, random_state=42)
    mi_top    = set(X_train_scaled.columns[np.argsort(mi_scores)[-20:]])

    # With only 16 training samples in 5-fold CV (8 PTLDS, 8 Rec), Lasso might fail to converge 
    # or select nothing. Adding try-except block just in case.
    try:
        lasso = LassoCV(cv=3, random_state=42, max_iter=10000) # inner cv=3 for tiny data
        lasso.fit(X_train_scaled, y_train)
        lasso_top = set(X_train_scaled.columns[np.argsort(np.abs(lasso.coef_))[-20:]])
    except:
        lasso_top = set()

    feature_votes = {}
    for feature in X_train_scaled.columns:
        votes = sum([feature in s for s in [anova_top, mi_top, lasso_top]])
        if votes > 0:
            feature_votes[feature] = votes

    consensus_df = (
        pd.DataFrame(list(feature_votes.items()), columns=['feature', 'votes'])
        .sort_values('votes', ascending=False)
    )
    if len(consensus_df) == 0:
        return np.array([])
    return consensus_df.head(5)['feature'].values


# ─────────────────────────────────────────────────────────────────────
#  MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────

def build_models():
    """All models: 3 baselines + 6 ensembles."""
    lr  = LogisticRegression(random_state=42, max_iter=1000) # Removed class_weight since perfectly balanced
    rf  = RandomForestClassifier(n_estimators=100, random_state=42)
    svm = SVC(kernel='rbf', probability=True, random_state=42)

    voting_soft = VotingClassifier(
        estimators=[
            ('lr',  LogisticRegression(random_state=42, max_iter=1000)),
            ('rf',  RandomForestClassifier(n_estimators=100, random_state=42)),
            ('svm', SVC(kernel='rbf', probability=True, random_state=42))
        ],
        voting='soft'
    )

    stacking = StackingClassifier(
        estimators=[
            ('lr',  LogisticRegression(random_state=42, max_iter=1000)),
            ('rf',  RandomForestClassifier(n_estimators=100, random_state=42)),
            ('svm', SVC(kernel='rbf', probability=True, random_state=42))
        ],
        final_estimator=LogisticRegression(random_state=42, max_iter=1000),
        cv=2, passthrough=False # cv=2 because fold size is tiny (16 samples)
    )

    gb = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=2,
        min_samples_split=5, min_samples_leaf=3, subsample=0.8, random_state=42
    )

    ada = AdaBoostClassifier(n_estimators=50, learning_rate=0.1, random_state=42)

    bagging_svm = BaggingClassifier(
        estimator=SVC(kernel='rbf', probability=True, random_state=42),
        n_estimators=20, max_samples=0.8, bootstrap=True, random_state=42
    )

    mega_voting = VotingClassifier(
        estimators=[
            ('lr',  LogisticRegression(random_state=42, max_iter=1000)),
            ('rf',  RandomForestClassifier(n_estimators=100, random_state=42)),
            ('svm', SVC(kernel='rbf', probability=True, random_state=42)),
            ('gb',  GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                        max_depth=2, min_samples_split=5, min_samples_leaf=3,
                        subsample=0.8, random_state=42)),
            ('ada', AdaBoostClassifier(n_estimators=50, learning_rate=0.1, random_state=42))
        ],
        voting='soft'
    )

    return {
        'Logistic Regression':            lr,
        'Random Forest':                  rf,
        'SVM (RBF)':                      svm,
        'Soft Voting (LR+RF+SVM)':        voting_soft,
        'Stacking (LR+RF+SVM→meta-LR)':  stacking,
        'Gradient Boosting':              gb,
        'AdaBoost':                       ada,
        'Bagging SVM':                    bagging_svm,
        'Mega Voting (5 models)':         mega_voting,
    }


# ─────────────────────────────────────────────────────────────────────
#  CROSS-VALIDATION WITH PER-FOLD PREPROCESSING
# ─────────────────────────────────────────────────────────────────────

def run_cv(models, X_raw, y, feature_subset=None, use_feature_selection=False):
    """
    Stratified 5-fold CV with proper per-fold preprocessing.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    cv_results = {}

    for name, clf in models.items():
        fold_aucs = []
        fold_sens = []
        fold_spec = []

        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_raw, y)):
            X_train_fold = X_raw.iloc[train_idx]
            X_test_fold  = X_raw.iloc[test_idx]
            y_train_fold = y.iloc[train_idx]
            y_test_fold  = y.iloc[test_idx]

            if len(y_test_fold.unique()) < 2:
                fold_aucs.append(np.nan)
                continue

            # 1. Drop features with >20% missing
            missing_ratio = X_train_fold.isnull().mean()
            features_to_keep = missing_ratio[missing_ratio < 0.2].index
            X_tr = X_train_fold[features_to_keep]
            X_te = X_test_fold[features_to_keep]

            # 2. Median imputation
            imputer = SimpleImputer(strategy='median')
            X_tr = pd.DataFrame(imputer.fit_transform(X_tr),
                                index=X_tr.index, columns=X_tr.columns)
            X_te = pd.DataFrame(imputer.transform(X_te),
                                index=X_te.index, columns=X_te.columns)

            # 3. Log2 transform
            X_tr = np.log2(X_tr + 1)
            X_te = np.log2(X_te + 1)

            # 4. Z-score scaling
            scaler = StandardScaler()
            X_tr = pd.DataFrame(scaler.fit_transform(X_tr),
                                index=X_tr.index, columns=X_tr.columns)
            X_te = pd.DataFrame(scaler.transform(X_te),
                                index=X_te.index, columns=X_te.columns)

            # 5. Feature selection (if applicable)
            if use_feature_selection:
                fold_features = select_consensus_features(X_tr, y_train_fold)
                valid = [f for f in fold_features if f in X_tr.columns]
                X_tr = X_tr[valid] if valid else X_tr
                X_te = X_te[valid] if valid else X_te
            elif feature_subset is not None:
                valid = [f for f in feature_subset if f in X_tr.columns]
                X_tr = X_tr[valid]
                X_te = X_te[valid]

            try:
                clf_clone = clone(clf)
                clf_clone.fit(X_tr, y_train_fold)
                y_proba = clf_clone.predict_proba(X_te)[:, 1]
                auc = roc_auc_score(y_test_fold, y_proba)
                fold_aucs.append(auc)

                # Get sensitivity/specificity at 0.5 threshold (balanced data)
                y_pred = (y_proba >= 0.5).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_test_fold, y_pred).ravel()
                fold_sens.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
                fold_spec.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
            except Exception as e:
                fold_aucs.append(np.nan)
                fold_sens.append(np.nan)
                fold_spec.append(np.nan)

        valid_aucs = [a for a in fold_aucs if not np.isnan(a)]
        valid_sens = [s for s in fold_sens if not np.isnan(s)]
        valid_spec = [s for s in fold_spec if not np.isnan(s)]

        cv_results[name] = {
            'mean_auc': np.mean(valid_aucs) if valid_aucs else 0.0,
            'std_auc':  np.std(valid_aucs) if valid_aucs else 0.0,
            'fold_aucs': fold_aucs,
            'mean_sens': np.mean(valid_sens) if valid_sens else 0.0,
            'mean_spec': np.mean(valid_spec) if valid_spec else 0.0,
        }

    return cv_results


def print_cv_results(cv_results, title):
    """Print CV results table."""
    print(f"\n{'Model':<35} | {'Mean AUC':>8} | {'±Std':>6} | {'Sens':>5} | {'Spec':>5} | Fold AUCs")
    print("-" * 110)
    for name, res in cv_results.items():
        fold_str = ', '.join([f"{a:.3f}" if not np.isnan(a) else "N/A" for a in res['fold_aucs']])
        print(f"{name:<35} | {res['mean_auc']:>8.3f} | ±{res['std_auc']:>5.3f} | {res['mean_sens']:>5.3f} | {res['mean_spec']:>5.3f} | {fold_str}")


# ─────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────

def main():
    print_section("PTLDS 1:1 BALANCED DATASET COMPARISON (n=20)")
    
    X_raw, y = load_balanced_data()
    print(f"  Loaded: {len(y)} patients ({int((y==0).sum())} Recovery, {int((y==1).sum())} PTLDS)")
    print(f"  Total analytes (features): {X_raw.shape[1]}\n")
    
    # ═══════════════════════════════════════════════════════════════
    #  EXPERIMENT 1: Train on ALL 65 FEATURES
    # ═══════════════════════════════════════════════════════════════
    print_section("EXPERIMENT 1: ALL 65 FEATURES (No Feature Selection)")
    models_all = build_models()
    cv_all = run_cv(models_all, X_raw, y, feature_subset=None)
    print_cv_results(cv_all, "All 65 Features")
    
    # ═══════════════════════════════════════════════════════════════
    #  EXPERIMENT 2: Per-fold feature selection (Top 5)
    # ═══════════════════════════════════════════════════════════════
    print_section("EXPERIMENT 2: PER-FOLD FEATURE SELECTION (Most Rigorous)")
    models_perfold = build_models()
    cv_perfold = run_cv(models_perfold, X_raw, y, use_feature_selection=True)
    print_cv_results(cv_perfold, "Per-Fold Selection")
    
    # 3-way comparison
    print_section("FINAL RANKED LIST — BALANCED DATASET")
    
    all_results = []
    experiments = {
        'All 65 Features': cv_all,
        'Per-Fold Selection': cv_perfold,
    }
    
    for exp_name, cv_res in experiments.items():
        for model_name, res in cv_res.items():
            all_results.append({
                'experiment': exp_name,
                'model': model_name,
                'mean_auc': res['mean_auc'],
                'std_auc': res['std_auc'],
                'mean_sens': res['mean_sens'],
                'mean_spec': res['mean_spec'],
            })
    
    all_results.sort(key=lambda x: x['mean_auc'], reverse=True)
    
    print(f"{'Rank':<5} | {'Experiment':<25} | {'Model':<35} | {'AUC':>5} | {'±Std':>6} | {'Sens':>5} | {'Spec':>5}")
    print("-" * 115)
    
    for i, r in enumerate(all_results[:10], 1):  # Show top 10
        marker = " ★" if i == 1 else ""
        print(f"{i:<5} | {r['experiment']:<25} | {r['model']:<35} | {r['mean_auc']:>5.3f} | ±{r['std_auc']:>5.3f} | {r['mean_sens']:>5.3f} | {r['mean_spec']:>5.3f}{marker}")


if __name__ == "__main__":
    main()
