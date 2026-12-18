#!/usr/bin/env python3
"""
Publication-Quality BRI + ML Risk Plot — 3 Outcome Groups
=========================================================
Professional styling for poster presentation at 600 DPI.
Uses final-visit PTLDS status for correct patient counts.
"""
import warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')

# ── Professional styling ──
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.linewidth': 1.2,
    'axes.titlesize': 15,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAFA',
    'axes.edgecolor': '#333333',
    'grid.color': '#E0E0E0',
    'grid.linewidth': 0.8,
})

# ── Load and Prepare Data ──
cytokine_data = pd.read_csv('./data/GSE84479_expression_raw.csv', index_col=0)
metadata = pd.read_csv('./data/GSE84479_metadata.csv', index_col=0)

subject_col = 'characteristics_ch1.0.subject id'
visit_col   = 'characteristics_ch1.1.visit number (1 = baseline)'
status_col  = 'characteristics_ch1.8.ptlds status [ptlds status  0 = returned to health, 1 = symptoms only, 2 = ptlds]'

metadata[subject_col] = metadata[subject_col].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
metadata[visit_col]   = metadata[visit_col].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
metadata[status_col]  = metadata[status_col].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()

# Use LAST non-NaN status (final clinical outcome)
patient_final_status = {}
metadata_sorted = metadata.sort_values(visit_col)
for idx, row in metadata_sorted.iterrows():
    subj   = row[subject_col]
    status = row[status_col]
    if status in ['0', '1', '2']:
        patient_final_status[subj] = status

patient_outcomes_3 = {}
patient_outcomes_binary = {}
for subj, status in patient_final_status.items():
    if status == '0':
        patient_outcomes_3[subj] = 'Recovery'
        patient_outcomes_binary[subj] = 0
    elif status == '1':
        patient_outcomes_3[subj] = 'Symptoms Only'
    elif status == '2':
        patient_outcomes_3[subj] = 'PTLDS'
        patient_outcomes_binary[subj] = 1

baseline_meta = metadata[
    (metadata[visit_col] == '1') &
    (metadata[subject_col].isin(patient_outcomes_3.keys()))
]
common_samples = cytokine_data.columns.intersection(baseline_meta.index)
baseline_meta  = baseline_meta.loc[common_samples]

X_all = cytokine_data[common_samples].T
y_3group = baseline_meta[subject_col].map(patient_outcomes_3)
X_all.columns = [str(c) for c in X_all.columns]

# BRI
ferritin = X_all['59'].fillna(X_all['59'].median())
il1ra    = X_all['38'].fillna(X_all['38'].median())
il1a     = X_all['3'].fillna(X_all['3'].median())
tpa      = X_all['63'].fillna(X_all['63'].median())
sdf1a    = X_all['17'].fillna(X_all['17'].median())
bri_all = (ferritin + il1ra) / (il1a + tpa + sdf1a).replace(0, 0.001)

# Train ML (binary: Recovery vs PTLDS)
binary_samples = baseline_meta[baseline_meta[subject_col].isin(patient_outcomes_binary.keys())].index
binary_samples = binary_samples.intersection(X_all.index)
X_train_raw = X_all.loc[binary_samples]
y_train = baseline_meta.loc[binary_samples, subject_col].map(patient_outcomes_binary)

panel_features = ['59', '17', '3', '38', '63']
X_train_6 = pd.concat([X_train_raw[panel_features], pd.DataFrame({'BRI': bri_all.loc[binary_samples]})], axis=1)
X_train_log = np.log2(X_train_6 + 1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_log)

model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_train_scaled, y_train)

# Predict ALL
X_all_6 = pd.concat([X_all[panel_features], pd.DataFrame({'BRI': bri_all})], axis=1)
X_all_log = np.log2(X_all_6 + 1)
X_all_scaled = scaler.transform(X_all_log)
y_proba_all = model.predict_proba(X_all_scaled)[:, 1]

df = pd.DataFrame({'BRI': bri_all, 'ML_Risk': y_proba_all * 100, 'Outcome': y_3group})

# ── Colors ──
colors = {
    'Recovery':      '#2E7D32',   # Deep green
    'Symptoms Only': '#E65100',   # Deep orange
    'PTLDS':         '#B71C1C',   # Deep red
}
fill_colors = {
    'Recovery':      '#66BB6A',
    'Symptoms Only': '#FFA726',
    'PTLDS':         '#EF5350',
}
markers = {'Recovery': 'o', 'Symptoms Only': 's', 'PTLDS': '^'}
order = ['Recovery', 'Symptoms Only', 'PTLDS']

# =====================================================
#  FIGURE 1: BRI vs ML Risk (Professional Scatterplot)
# =====================================================
fig1, ax1 = plt.subplots(figsize=(9, 7))

# Shaded quadrants with very subtle color
ax1.fill_between([0, 20], 50, 105, alpha=0.06, color='#B71C1C', zorder=0)
ax1.fill_between([20, 350], 0, 50, alpha=0.06, color='#2E7D32', zorder=0)

# Decision lines
ax1.axhline(50, color='#555555', linestyle=':', lw=1.5, alpha=0.8, zorder=1)
ax1.axvline(20, color='#B71C1C', linestyle=':', lw=1.5, alpha=0.6, zorder=1)

# Scatter with professional styling
for group in order:
    sub = df[df['Outcome'] == group]
    ax1.scatter(sub['BRI'], sub['ML_Risk'],
                c=fill_colors[group], marker=markers[group],
                s=110, alpha=0.85, edgecolors=colors[group], linewidths=1.3,
                label=f'{group} (n={len(sub)})', zorder=5)

# Quadrant labels — subtle
ax1.text(8, 98, 'HIGH RISK', ha='center', va='top', fontsize=9, fontweight='bold',
         color='#B71C1C', alpha=0.5, fontstyle='italic')
ax1.text(150, 3, 'LOW RISK', ha='center', va='bottom', fontsize=9, fontweight='bold',
         color='#2E7D32', alpha=0.5, fontstyle='italic')

ax1.set_xlabel('Blunted Response Index (BRI)', fontweight='bold')
ax1.set_ylabel('ML Predicted PTLDS Risk (%)', fontweight='bold')
ax1.set_title('BRI Score vs. ML Predicted PTLDS Risk\nAcross Three Clinical Outcome Groups',
              fontweight='bold', pad=12)

# Custom legend
legend_handles = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=fill_colors['Recovery'],
           markeredgecolor=colors['Recovery'], markersize=10, label=f'Recovery (n={(df["Outcome"]=="Recovery").sum()})'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=fill_colors['Symptoms Only'],
           markeredgecolor=colors['Symptoms Only'], markersize=10, label=f'Symptoms Only (n={(df["Outcome"]=="Symptoms Only").sum()})'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor=fill_colors['PTLDS'],
           markeredgecolor=colors['PTLDS'], markersize=10, label=f'PTLDS (n={(df["Outcome"]=="PTLDS").sum()})'),
    Line2D([0], [0], color='#555555', linestyle=':', lw=1.5, label='ML Decision Boundary (50%)'),
    Line2D([0], [0], color='#B71C1C', linestyle=':', lw=1.5, label='BRI Clinical Cutoff (20)'),
]
ax1.legend(handles=legend_handles, loc='center right', framealpha=0.9, edgecolor='#CCCCCC')

ax1.set_xlim(-5, max(df['BRI']) * 1.05)
ax1.set_ylim(-5, 105)
ax1.grid(True, linestyle='--', alpha=0.4)

# Add panel label
ax1.text(-0.08, 1.05, 'A', transform=ax1.transAxes, fontsize=20, fontweight='bold', va='top')

plt.tight_layout()
plt.savefig('poster_bri_vs_ml_professional.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.close()

# =====================================================
#  FIGURE 2: ML Risk Distribution by Group (Violin + Strip)
# =====================================================
fig2, ax2 = plt.subplots(figsize=(8, 7))

# Violin plot for distribution shape
parts = ax2.violinplot(
    [df[df['Outcome'] == g]['ML_Risk'].values for g in order],
    positions=[0, 1, 2], showmeans=False, showmedians=False, showextrema=False
)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(fill_colors[order[i]])
    pc.set_edgecolor(colors[order[i]])
    pc.set_alpha(0.25)
    pc.set_linewidth(1.5)

# Box overlay
bp = ax2.boxplot(
    [df[df['Outcome'] == g]['ML_Risk'].values for g in order],
    positions=[0, 1, 2], widths=0.2, patch_artist=True,
    showfliers=False, zorder=3
)
for i, patch in enumerate(bp['boxes']):
    patch.set_facecolor('white')
    patch.set_edgecolor(colors[order[i]])
    patch.set_linewidth(1.5)
for element in ['whiskers', 'caps']:
    for line in bp[element]:
        line.set_color('#555555')
        line.set_linewidth(1.2)
for median in bp['medians']:
    median.set_color('#333333')
    median.set_linewidth(2)

# Strip plot (individual patients)
for i, group in enumerate(order):
    sub = df[df['Outcome'] == group]
    jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(sub))
    ax2.scatter(i + jitter, sub['ML_Risk'],
                c=fill_colors[group], marker=markers[group],
                s=80, alpha=0.8, edgecolors=colors[group], linewidths=1, zorder=4)

# Decision boundary
ax2.axhline(50, color='#333333', linestyle='--', lw=2, alpha=0.6, label='ML Decision Boundary (50%)')

# Annotations
for i, group in enumerate(order):
    sub = df[df['Outcome'] == group]
    flagged = (sub['ML_Risk'] >= 50).sum()
    mean_risk = sub['ML_Risk'].mean()
    
    text = f"n = {len(sub)}\nMean Risk = {mean_risk:.0f}%\n"
    if flagged > 0:
        text += f"⚠ {flagged} flagged high-risk"
    else:
        text += f"✓ 0 flagged"
    
    ax2.text(i, -18, text, ha='center', va='top', fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor=fill_colors[group], alpha=0.12,
                       edgecolor=colors[group], linewidth=1))

ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels(['Recovery', 'Symptoms Only', 'PTLDS'], fontweight='bold')
ax2.set_xlabel('Final Clinical Outcome (6 Months Post-Treatment)', fontweight='bold')
ax2.set_ylabel('ML Predicted PTLDS Risk (%)', fontweight='bold')
ax2.set_title('Random Forest Risk Score Distribution\nby Clinical Outcome Group',
              fontweight='bold', pad=12)
ax2.legend(loc='upper left', framealpha=0.9, edgecolor='#CCCCCC')
ax2.set_ylim(-30, 110)
ax2.grid(True, axis='y', linestyle='--', alpha=0.4)

ax2.text(-0.08, 1.05, 'B', transform=ax2.transAxes, fontsize=20, fontweight='bold', va='top')

plt.tight_layout()
plt.savefig('poster_ml_risk_distribution_professional.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.close()

# =====================================================
#  FIGURE 3: BRI Distribution by Group (Professional)
# =====================================================
fig3, ax3 = plt.subplots(figsize=(8, 7))

# Violin
parts3 = ax3.violinplot(
    [df[df['Outcome'] == g]['BRI'].values for g in order],
    positions=[0, 1, 2], showmeans=False, showmedians=False, showextrema=False
)
for i, pc in enumerate(parts3['bodies']):
    pc.set_facecolor(fill_colors[order[i]])
    pc.set_edgecolor(colors[order[i]])
    pc.set_alpha(0.25)
    pc.set_linewidth(1.5)

# Box overlay
bp3 = ax3.boxplot(
    [df[df['Outcome'] == g]['BRI'].values for g in order],
    positions=[0, 1, 2], widths=0.2, patch_artist=True,
    showfliers=False, zorder=3
)
for i, patch in enumerate(bp3['boxes']):
    patch.set_facecolor('white')
    patch.set_edgecolor(colors[order[i]])
    patch.set_linewidth(1.5)
for element in ['whiskers', 'caps']:
    for line in bp3[element]:
        line.set_color('#555555')
        line.set_linewidth(1.2)
for median in bp3['medians']:
    median.set_color('#333333')
    median.set_linewidth(2)

# Strip
for i, group in enumerate(order):
    sub = df[df['Outcome'] == group]
    jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(sub))
    ax3.scatter(i + jitter, sub['BRI'],
                c=fill_colors[group], marker=markers[group],
                s=80, alpha=0.8, edgecolors=colors[group], linewidths=1, zorder=4)

# Mean diamonds
for i, group in enumerate(order):
    mean_val = df[df['Outcome'] == group]['BRI'].mean()
    ax3.plot(i, mean_val, marker='D', markersize=11, color='#333333',
             markeredgecolor='white', markeredgewidth=1.5, zorder=6)

# Cutoff
ax3.axhline(20, color='#B71C1C', linestyle='--', lw=2, alpha=0.7, label='Proposed Clinical Cutoff (BRI = 20)')

# Annotations
for i, group in enumerate(order):
    sub = df[df['Outcome'] == group]
    below = (sub['BRI'] < 20).sum()
    pct = below / len(sub) * 100
    text = f"n = {len(sub)}\nMean BRI = {sub['BRI'].mean():.1f}\n{below}/{len(sub)} ({pct:.0f}%) below cutoff"
    ax3.text(i, -25, text, ha='center', va='top', fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor=fill_colors[group], alpha=0.12,
                       edgecolor=colors[group], linewidth=1))

ax3.set_xticks([0, 1, 2])
ax3.set_xticklabels(['Recovery', 'Symptoms Only', 'PTLDS'], fontweight='bold')
ax3.set_xlabel('Final Clinical Outcome (6 Months Post-Treatment)', fontweight='bold')
ax3.set_ylabel('Blunted Response Index (BRI)', fontweight='bold')
ax3.set_title('BRI Score Distribution\nAcross Three Clinical Outcome Groups',
              fontweight='bold', pad=12)
ax3.legend(loc='upper right', framealpha=0.9, edgecolor='#CCCCCC')
ax3.set_ylim(-45, 330)
ax3.grid(True, axis='y', linestyle='--', alpha=0.4)

ax3.text(-0.08, 1.05, 'C', transform=ax3.transAxes, fontsize=20, fontweight='bold', va='top')

plt.tight_layout()
plt.savefig('poster_bri_distribution_professional.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.close()

print("All professional plots saved at 600 DPI:")
print("  1. poster_bri_vs_ml_professional.png        (Panel A)")
print("  2. poster_ml_risk_distribution_professional.png (Panel B)")
print("  3. poster_bri_distribution_professional.png  (Panel C)")
