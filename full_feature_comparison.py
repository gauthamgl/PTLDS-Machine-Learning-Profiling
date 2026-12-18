#!/usr/bin/env python3
"""
PTLDS Full-Feature Training Pipeline
======================================
Trains all models (baselines + ensembles) on ALL 65 immunological analytes
instead of the 5-feature consensus panel. Compares results to see if
using all available data improves classification accuracy.

Two experiments:
  A) All 65 features (no feature selection)
  B) Top-5 consensus panel (original approach)

Both evaluated with Stratified 5-Fold Cross-Validation.
"""

import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split, StratifiedKFold
)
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
#  DATA LOADING
# ─────────────────────────────────────────────────────────────────────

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

    X_raw = X_raw.dropna(axis=1, thresh=int(0.5 * len(X_raw)))
    return X_raw, y


def select_consensus_features(X_train_scaled, y_train):
    """Original consensus feature selection: ANOVA + MI + LASSO, ≥2/3 vote."""
    k = min(20, X_train_scaled.shape[1])

    selector_anova = SelectKBest(f_classif, k=k)
    selector_anova.fit(X_train_scaled, y_train)
    anova_top = set(X_train_scaled.columns[np.argsort(selector_anova.scores_)[-20:]])

    mi_scores = mutual_info_classif(X_train_scaled, y_train, random_state=42)
    mi_top    = set(X_train_scaled.columns[np.argsort(mi_scores)[-20:]])

    lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
    lasso.fit(X_train_scaled, y_train)
    lasso_top = set(X_train_scaled.columns[np.argsort(np.abs(lasso.coef_))[-20:]])

    feature_votes = {}
    for feature in X_train_scaled.columns:
        votes = sum([feature in s for s in [anova_top, mi_top, lasso_top]])
        if votes > 0:
            feature_votes[feature] = votes

    consensus_df = (
        pd.DataFrame(list(feature_votes.items()), columns=['feature', 'votes'])
        .sort_values('votes', ascending=False)
    )
    return consensus_df.head(5)['feature'].values


# ─────────────────────────────────────────────────────────────────────
#  MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────

def build_models():
    """All models: 3 baselines + 6 ensembles."""
    lr  = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
    rf  = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    svm = SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced')

    voting_soft = VotingClassifier(
        estimators=[
            ('lr',  LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)),
            ('rf',  RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')),
            ('svm', SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'))
        ],
        voting='soft'
    )

    stacking = StackingClassifier(
        estimators=[
            ('lr',  LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)),
            ('rf',  RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')),
            ('svm', SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'))
        ],
        final_estimator=LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
        cv=3, passthrough=False
    )

    gb = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=2,
        min_samples_split=5, min_samples_leaf=3, subsample=0.8, random_state=42
    )

    ada = AdaBoostClassifier(n_estimators=50, learning_rate=0.1, random_state=42)

    bagging_svm = BaggingClassifier(
        estimator=SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced'),
        n_estimators=20, max_samples=0.8, bootstrap=True, random_state=42
    )

    mega_voting = VotingClassifier(
        estimators=[
            ('lr',  LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)),
            ('rf',  RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')),
            ('svm', SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced')),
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
    
    Args:
        models: dict of model name → sklearn estimator
        X_raw: raw (unprocessed) feature matrix
        y: labels
        feature_subset: if provided, subset to these features AFTER preprocessing.
                        If None, use ALL features.
        use_feature_selection: if True, run consensus feature selection within each fold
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
                fold_sens.append(np.nan)
                fold_spec.append(np.nan)
                continue

            # --- Preprocess within fold ---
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
                X_tr = X_tr[valid]
                X_te = X_te[valid]
            elif feature_subset is not None:
                valid = [f for f in feature_subset if f in X_tr.columns]
                X_tr = X_tr[valid]
                X_te = X_te[valid]
            # else: use ALL features

            try:
                clf_clone = clone(clf)
                clf_clone.fit(X_tr, y_train_fold)
                y_proba = clf_clone.predict_proba(X_te)[:, 1]
                auc = roc_auc_score(y_test_fold, y_proba)
                fold_aucs.append(auc)

                # Get sensitivity/specificity at optimal threshold
                fpr, tpr, thresholds = roc_curve(y_test_fold, y_proba)
                opt_idx = np.argmax(tpr - fpr)
                opt_thresh = thresholds[opt_idx]
                y_pred = (y_proba >= opt_thresh).astype(int)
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


def run_holdout(models, X_raw, y, feature_subset=None):
    """Train/test split evaluation."""
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.3, random_state=42, stratify=y
    )

    # Preprocess
    missing_ratio = X_train_raw.isnull().mean()
    features_to_keep = missing_ratio[missing_ratio < 0.2].index
    X_tr = X_train_raw[features_to_keep]
    X_te = X_test_raw[features_to_keep]

    imputer = SimpleImputer(strategy='median')
    X_tr = pd.DataFrame(imputer.fit_transform(X_tr), index=X_tr.index, columns=X_tr.columns)
    X_te = pd.DataFrame(imputer.transform(X_te), index=X_te.index, columns=X_te.columns)

    X_tr = np.log2(X_tr + 1)
    X_te = np.log2(X_te + 1)

    scaler = StandardScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(X_tr), index=X_tr.index, columns=X_tr.columns)
    X_te = pd.DataFrame(scaler.transform(X_te), index=X_te.index, columns=X_te.columns)

    if feature_subset is not None:
        valid = [f for f in feature_subset if f in X_tr.columns]
        X_tr = X_tr[valid]
        X_te = X_te[valid]

    n_features = X_tr.shape[1]
    print(f"  Training on {n_features} features, {len(y_train)} train / {len(y_test)} test samples")
    print(f"  Train: {int((y_train==0).sum())} Recovery, {int((y_train==1).sum())} PTLDS")
    print(f"  Test:  {int((y_test==0).sum())} Recovery, {int((y_test==1).sum())} PTLDS\n")

    header = f"{'Model':<35} | {'AUC':>5} | {'Sens':>5} | {'Spec':>5} | {'Prec':>5} | {'Rec':>5} | {'F1':>5}"
    print(header)
    print("-" * len(header))

    results = {}
    for name, clf in models.items():
        clf.fit(X_tr, y_train)
        y_proba = clf.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_test, y_proba)

        fpr, tpr, thresholds = roc_curve(y_test, y_proba)
        opt_idx = np.argmax(tpr - fpr)
        y_pred = (y_proba >= thresholds[opt_idx]).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)

        print(f"{name:<35} | {auc:>5.3f} | {sensitivity:>5.3f} | {specificity:>5.3f} | {prec:>5.3f} | {rec:>5.3f} | {f1:>5.3f}")
        results[name] = {
            'auc': auc, 'sensitivity': sensitivity, 'specificity': specificity,
            'precision': prec, 'recall': rec, 'f1': f1,
            'confusion': (tn, fp, fn, tp)
        }

    return results


def print_cv_results(cv_results, title):
    """Print CV results table."""
    print(f"\n{'Model':<35} | {'Mean AUC':>8} | {'±Std':>6} | {'Sens':>5} | {'Spec':>5} | Fold AUCs")
    print("-" * 110)
    for name, res in cv_results.items():
        fold_str = ', '.join([f"{a:.3f}" if not np.isnan(a) else "N/A" for a in res['fold_aucs']])
        print(f"{name:<35} | {res['mean_auc']:>8.3f} | ±{res['std_auc']:>5.3f} | {res['mean_sens']:>5.3f} | {res['mean_spec']:>5.3f} | {fold_str}")


def print_head_to_head(cv_5feat, cv_all):
    """Side-by-side comparison."""
    print_section("HEAD-TO-HEAD COMPARISON: 5 Features vs All 65 Features")
    
    print(f"{'Model':<35} | {'5-feat AUC':>10} | {'All-feat AUC':>12} | {'Δ AUC':>7} | {'Winner':>12}")
    print("-" * 95)
    
    improvements = []
    for name in cv_5feat:
        auc_5 = cv_5feat[name]['mean_auc']
        auc_all = cv_all[name]['mean_auc']
        diff = auc_all - auc_5
        improvements.append(diff)
        
        if diff > 0.01:
            winner = "ALL FEAT ↑"
        elif diff < -0.01:
            winner = "5-FEAT ↑"
        else:
            winner = "~TIE"
        
        print(f"{name:<35} | {auc_5:>10.3f} | {auc_all:>12.3f} | {diff:>+7.3f} | {winner:>12}")
    
    avg_improvement = np.mean(improvements)
    print(f"\n  Average AUC change (all features vs 5 features): {avg_improvement:>+.3f}")
    
    # Best model across both experiments
    best_5_name = max(cv_5feat, key=lambda k: cv_5feat[k]['mean_auc'])
    best_5_auc  = cv_5feat[best_5_name]['mean_auc']
    best_all_name = max(cv_all, key=lambda k: cv_all[k]['mean_auc'])
    best_all_auc  = cv_all[best_all_name]['mean_auc']
    
    print(f"\n  Best model (5 features):   {best_5_name} → AUC = {best_5_auc:.3f}")
    print(f"  Best model (65 features):  {best_all_name} → AUC = {best_all_auc:.3f}")
    
    overall_diff = best_all_auc - best_5_auc
    if overall_diff > 0:
        print(f"\n  ★ Using all 65 features improved the best AUC by +{overall_diff:.3f}")
    elif overall_diff < 0:
        print(f"\n  ★ Using 5 selected features was BETTER by +{abs(overall_diff):.3f}")
    else:
        print(f"\n  ★ No difference between the two approaches")


# ─────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────

def main():
    print_section("PTLDS FULL-FEATURE vs SELECTED-FEATURE COMPARISON")
    
    X_raw, y = load_data()
    print(f"  Loaded: {len(y)} patients ({int((y==0).sum())} Recovery, {int((y==1).sum())} PTLDS)")
    print(f"  Total analytes (features): {X_raw.shape[1]}")
    
    # --- Get the top-5 consensus features (for comparison) ---
    # Preprocess full training set to get feature names
    X_train_raw, _, y_train, _ = train_test_split(X_raw, y, test_size=0.3, random_state=42, stratify=y)
    
    missing_ratio = X_train_raw.isnull().mean()
    features_to_keep = missing_ratio[missing_ratio < 0.2].index
    X_tr_temp = X_train_raw[features_to_keep]
    imputer = SimpleImputer(strategy='median')
    X_tr_temp = pd.DataFrame(imputer.fit_transform(X_tr_temp), index=X_tr_temp.index, columns=X_tr_temp.columns)
    X_tr_temp = np.log2(X_tr_temp + 1)
    scaler = StandardScaler()
    X_tr_temp = pd.DataFrame(scaler.fit_transform(X_tr_temp), index=X_tr_temp.index, columns=X_tr_temp.columns)
    
    top5_features = select_consensus_features(X_tr_temp, y_train)
    print(f"  Top-5 consensus features: {', '.join(map(str, top5_features))}")
    
    # ═══════════════════════════════════════════════════════════════
    #  EXPERIMENT A: Train on TOP-5 FEATURES (Original approach)
    # ═══════════════════════════════════════════════════════════════
    print_section("EXPERIMENT A: TOP-5 SELECTED FEATURES (Original Approach)")
    
    print("  --- Holdout Test Set ---")
    models_a_holdout = build_models()
    holdout_5feat = run_holdout(models_a_holdout, X_raw, y, feature_subset=top5_features)
    
    print("\n  --- Stratified 5-Fold Cross-Validation ---")
    models_a_cv = build_models()
    cv_5feat = run_cv(models_a_cv, X_raw, y, feature_subset=top5_features)
    print_cv_results(cv_5feat, "5 Features")
    
    # ═══════════════════════════════════════════════════════════════
    #  EXPERIMENT B: Train on ALL 65 FEATURES (No feature selection)
    # ═══════════════════════════════════════════════════════════════
    print_section("EXPERIMENT B: ALL 65 FEATURES (No Feature Selection)")
    
    print("  --- Holdout Test Set ---")
    models_b_holdout = build_models()
    holdout_all = run_holdout(models_b_holdout, X_raw, y, feature_subset=None)
    
    print("\n  --- Stratified 5-Fold Cross-Validation ---")
    models_b_cv = build_models()
    cv_all = run_cv(models_b_cv, X_raw, y, feature_subset=None)
    print_cv_results(cv_all, "All 65 Features")
    
    # ═══════════════════════════════════════════════════════════════
    #  EXPERIMENT C: Per-fold feature selection (proper CV)
    # ═══════════════════════════════════════════════════════════════
    print_section("EXPERIMENT C: PER-FOLD FEATURE SELECTION (Most Rigorous)")
    print("  Feature selection is repeated INSIDE each CV fold to prevent data leakage.\n")
    
    models_c_cv = build_models()
    cv_perfold = run_cv(models_c_cv, X_raw, y, use_feature_selection=True)
    print_cv_results(cv_perfold, "Per-Fold Selection")
    
    # ═══════════════════════════════════════════════════════════════
    #  HEAD-TO-HEAD COMPARISONS
    # ═══════════════════════════════════════════════════════════════
    print_head_to_head(cv_5feat, cv_all)
    
    # 3-way comparison
    print_section("3-WAY COMPARISON: Best AUC per Experiment")
    
    experiments = {
        'A: Top-5 Features':        cv_5feat,
        'B: All 65 Features':       cv_all,
        'C: Per-Fold Selection':    cv_perfold,
    }
    
    print(f"{'Experiment':<30} | {'Best Model':<35} | {'Mean AUC':>8} | {'±Std':>6}")
    print("-" * 90)
    
    for exp_name, cv_res in experiments.items():
        best_name = max(cv_res, key=lambda k: cv_res[k]['mean_auc'])
        best = cv_res[best_name]
        print(f"{exp_name:<30} | {best_name:<35} | {best['mean_auc']:>8.3f} | ±{best['std_auc']:>5.3f}")
    
    # Full ranked list across all experiments
    print_section("FULL RANKED LIST — ALL EXPERIMENTS COMBINED")
    
    all_results = []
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
    
    for i, r in enumerate(all_results[:15], 1):  # Show top 15
        marker = " ★" if i == 1 else ""
        print(f"{i:<5} | {r['experiment']:<25} | {r['model']:<35} | {r['mean_auc']:>5.3f} | ±{r['std_auc']:>5.3f} | {r['mean_sens']:>5.3f} | {r['mean_spec']:>5.3f}{marker}")
    
    # Final conclusion
    best = all_results[0]
    print_section("CONCLUSION")
    print(f"""
  ★ OVERALL BEST: {best['model']}
    Experiment:  {best['experiment']}
    Mean AUC:    {best['mean_auc']:.3f} ± {best['std_auc']:.3f}
    Sensitivity: {best['mean_sens']:.3f}
    Specificity: {best['mean_spec']:.3f}
    
  INTERPRETATION:
  - If ALL-65 features wins:  The feature selection was too aggressive,
    discarding useful information. More features = more signal captured.
  - If TOP-5 features wins:   The curse of dimensionality is real.
    65 features with 10 PTLDS patients = overfitting. Feature selection
    acts as regularization, improving generalization.
  - If PER-FOLD wins:        This is the most rigorous approach.
    Feature selection done within each fold prevents optimistic bias.
    """)


if __name__ == "__main__":
    main()
