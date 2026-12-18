#!/usr/bin/env python3
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

warnings.filterwarnings('ignore')

# Set standard styles for high-quality publication plots
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

def draw_pipeline_diagram():
    """Plot 1: ML Pipeline Diagram"""
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.axis('off')
    
    # Define boxes
    boxes = [
        {"y": 0.85, "text": "Raw Baseline Data\n64 Patients, 65 Analytes", "color": "#E3F2FD"},
        {"y": 0.65, "text": "Consensus Feature Selection\n• ANOVA F-Test\n• Mutual Information\n• LASSO Regularization", "color": "#FFF9C4"},
        {"y": 0.45, "text": "5-Biomarker Signature\nFerritin, IL-1ra, SDF-1a, IL-1a, tPA", "color": "#E8F5E9"},
        {"y": 0.25, "text": "Feature Engineering\nBlunted Response Index (BRI)", "color": "#F3E5F5"},
        {"y": 0.05, "text": "Random Forest Classifier\nEvaluation & Prediction\n(AUC = 0.812)", "color": "#FFEBEE"}
    ]
    
    for i, b in enumerate(boxes):
        # Draw box
        rect = patches.FancyBboxPatch((0.2, b['y']), 0.6, 0.12, boxstyle="round,pad=0.05", 
                                      linewidth=2, edgecolor='black', facecolor=b['color'])
        ax.add_patch(rect)
        # Add text
        ax.text(0.5, b['y'] + 0.06, b['text'], ha='center', va='center', fontsize=14, fontweight='bold', wrap=True)
        
        # Draw arrow to next box
        if i < len(boxes) - 1:
            ax.annotate('', xy=(0.5, boxes[i+1]['y'] + 0.14), xytext=(0.5, b['y']),
                        arrowprops=dict(facecolor='black', width=3, headwidth=10, shrink=0.05))
            
    plt.title("Machine Learning Predictive Pipeline", fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('poster_plot1_pipeline.png', dpi=600, bbox_inches='tight')
    plt.close()


def draw_bar_chart():
    """Plot 2: Day 1 Proteomic Deficits vs Month 6 Transcriptomic Surges"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Data
    labels = ['Ferritin', 'IL-1ra / IL1RN', 'tPA / PLAT']
    day1_proteomic = [-54, -59, -20]
    month6_transcriptomic = [0, 356, 401] # 0 for Ferritin as we don't have the data in text
    
    x = np.arange(len(labels))
    width = 0.35
    
    # Blue bars for deficits, Red bars for surges
    bars1 = ax.bar(x - width/2, day1_proteomic, width, label='Day 1 (Proteomic Level)', color='#1976D2', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, month6_transcriptomic, width, label='Month 6 (Gene Expression)', color='#D32F2F', edgecolor='black', linewidth=1.5)
    
    ax.axhline(0, color='black', linewidth=1.5)
    
    ax.set_ylabel('Percentage Change (%) vs Recovery Group', fontweight='bold')
    ax.set_title('The Blunted Acute Response & Chronic Transcriptomic Rebound', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.legend(fontsize=12, loc='upper left')
    
    # Add text labels on bars
    for bar in bars1:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval - 15, f"{yval}%", ha='center', va='top', color='white', fontweight='bold', fontsize=12)
        
    for bar in bars2:
        yval = bar.get_height()
        if yval != 0:
            ax.text(bar.get_x() + bar.get_width()/2, yval + 10, f"+{yval}%", ha='center', va='bottom', color='black', fontweight='bold', fontsize=12)
        else:
            ax.text(bar.get_x() + bar.get_width()/2, 10, "N/A", ha='center', va='bottom', color='black', fontsize=10, style='italic')
            
    # Adjust y-limits to fit text
    ax.set_ylim(-100, 500)
    
    plt.tight_layout()
    plt.savefig('poster_plot2_rebound_chart.png', dpi=600, bbox_inches='tight')
    plt.close()


def load_data():
    """Load GSE84479 for ROC and Scatterplot generation."""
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
    ferritin = X['59'].fillna(X['59'].median())
    il1ra    = X['38'].fillna(X['38'].median())
    il1a     = X['3'].fillna(X['3'].median())
    tpa      = X['63'].fillna(X['63'].median())
    sdf1a    = X['17'].fillna(X['17'].median())
    
    numerator = ferritin + il1ra
    denominator = il1a + tpa + sdf1a
    denominator = denominator.replace(0, 0.001)
    
    return numerator / denominator


def draw_roc_and_scatter():
    """Plot 3: ROC Curve (Left) and BRI Scatterplot (Right)"""
    X_raw, y = load_data()
    bri_scores = calculate_bri(X_raw)
    
    # Prepare 6-feature dataset
    panel_features = ['59', '17', '3', '38', '63']
    X_5 = X_raw[panel_features]
    X_combined = pd.concat([X_5, pd.DataFrame({'BRI': bri_scores})], axis=1)
    
    # Generate Cross-Validated ROC Curve
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    
    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    for train, test in cv.split(X_combined, y):
        X_tr, X_te = X_combined.iloc[train], X_combined.iloc[test]
        y_tr, y_te = y.iloc[train], y.iloc[test]
        
        if len(y_te.unique()) < 2:
            continue
            
        # Log2 + Scale
        X_tr = np.log2(X_tr + 1)
        X_te = np.log2(X_te + 1)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
        
        model.fit(X_tr, y_tr)
        y_proba = model.predict_proba(X_te)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_te, y_proba)
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        
        # Interpolate TPR to average them later
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        
        # ax1.plot(fpr, tpr, color='lightgray', lw=1, alpha=0.5) # Plot individual folds if desired
        
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(aucs) # Should be ~0.812
    
    # --- PANEL 1: ROC CURVE ---
    ax1.plot(mean_fpr, mean_tpr, color='#1976D2', lw=3, label=f'6-Feature Random Forest\n(Mean AUC = {mean_auc:.3f})')
    ax1.plot([0, 1], [0, 1], linestyle='--', lw=2, color='gray', label='Random Guess')
    
    ax1.set_xlim([-0.05, 1.05])
    ax1.set_ylim([-0.05, 1.05])
    ax1.set_xlabel('False Positive Rate (1 - Specificity)', fontweight='bold')
    ax1.set_ylabel('True Positive Rate (Sensitivity)', fontweight='bold')
    ax1.set_title('Cross-Validated ROC Curve', fontsize=16, fontweight='bold', pad=15)
    ax1.legend(loc="lower right", fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # --- PANEL 2: BRI SCATTERPLOT ---
    df_plot = pd.DataFrame({'BRI': bri_scores, 'Outcome': y.map({0: 'Recovery', 1: 'PTLDS'})})
    
    # Use stripplot + boxplot for beautiful distribution visualization
    sns.boxplot(x='Outcome', y='BRI', data=df_plot, ax=ax2, width=0.4, color='white', linewidth=2, fliersize=0)
    sns.stripplot(x='Outcome', y='BRI', data=df_plot, ax=ax2, size=8, jitter=0.2, alpha=0.7, 
                  palette={'Recovery': '#4CAF50', 'PTLDS': '#D32F2F'}, edgecolor='black', linewidth=1)
    
    # Draw clinical cutoff line at BRI = 20
    ax2.axhline(20, color='red', linestyle='--', lw=2, label='Proposed Clinical Cutoff (BRI = 20)')
    
    ax2.set_xlabel('Clinical Outcome', fontweight='bold')
    ax2.set_ylabel('Blunted Response Index (BRI)', fontweight='bold')
    ax2.set_title('Patient Separation by BRI Score', fontsize=16, fontweight='bold', pad=15)
    ax2.legend(fontsize=12)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('poster_plot3_roc_and_scatter.png', dpi=600, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    print("Generating Plot 1: ML Pipeline Diagram...")
    draw_pipeline_diagram()
    print("Generating Plot 2: Bar Chart (Day 1 vs Month 6)...")
    draw_bar_chart()
    print("Generating Plot 3: ROC Curve and BRI Scatterplot...")
    draw_roc_and_scatter()
    print("All plots successfully generated and saved at 600 DPI.")
