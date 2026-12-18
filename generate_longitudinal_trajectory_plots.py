#!/usr/bin/env python3
"""
Generate individual longitudinal trajectory plots for 5 key immune proteins,
split by PTLDS vs Recovery outcome groups across all 6 visits.
Style: gray background, coral/pink for PTLDS, gold for Recovery, circle markers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'sans-serif'

# ── Load data ────────────────────────────────────────────────────────────────
expr = pd.read_csv('./data/GSE84479_expression_raw.csv', index_col=0)
meta = pd.read_csv('./data/GSE84479_metadata.csv', index_col=0)

subject_col = 'characteristics_ch1.0.subject id'
visit_col   = 'characteristics_ch1.1.visit number (1 = baseline)'
status_col  = 'characteristics_ch1.8.ptlds status [ptlds status  0 = returned to health, 1 = symptoms only, 2 = ptlds]'

# Clean columns
for col in [subject_col, visit_col, status_col]:
    meta[col] = meta[col].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()

# Build patient → outcome mapping (0 = Recovery, 2 = PTLDS)
patient_outcomes = {}
for idx, row in meta.iterrows():
    subj   = row[subject_col]
    status = row[status_col]
    if status == '0':
        patient_outcomes[subj] = 'Recovery'
    elif status == '2':
        patient_outcomes[subj] = 'PTLDS'

# ── Feature ID → protein name mapping ────────────────────────────────────────
proteins = {
    59: 'Ferritin',
    17: 'SDF-1a',
    63: 'tPA',
    3:  'IL-1a',
    38: 'IL-1ra',
}

visits = [1, 2, 3, 4, 5, 6]

# ── Compute mean concentrations per visit per outcome ────────────────────────
records = []
for visit in visits:
    visit_meta = meta[meta[visit_col] == str(visit)]
    for outcome_label in ['PTLDS', 'Recovery']:
        outcome_subjects = {s for s, o in patient_outcomes.items() if o == outcome_label}
        visit_samples = visit_meta[visit_meta[subject_col].isin(outcome_subjects)].index
        common = expr.columns.intersection(visit_samples)
        if len(common) == 0:
            continue
        for fid, pname in proteins.items():
            val = expr.loc[fid, common].astype(float).mean()
            records.append({
                'visit': visit,
                'outcome': outcome_label,
                'protein': pname,
                'feature_id': fid,
                'concentration': val,
            })

df = pd.DataFrame(records)

# ── Plot styling ─────────────────────────────────────────────────────────────
COLOR_PTLDS    = '#E8837C'   # coral/salmon pink
COLOR_RECOVERY = '#D4A843'   # muted gold
BG_COLOR       = '#D8D8D8'   # gray background matching the reference image

protein_order = ['Ferritin', 'SDF-1a', 'tPA', 'IL-1a', 'IL-1ra']

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes_flat = axes.flatten()

for i, pname in enumerate(protein_order):
    ax = axes_flat[i]
    ax.set_facecolor(BG_COLOR)

    for outcome, color in [('PTLDS', COLOR_PTLDS), ('Recovery', COLOR_RECOVERY)]:
        subset = df[(df['protein'] == pname) & (df['outcome'] == outcome)].sort_values('visit')
        ax.plot(
            subset['visit'], subset['concentration'],
            marker='o', markersize=7, linewidth=2,
            color=color, label=outcome,
        )

    ax.set_title(f'Longitudinal Trajectory: {pname}', fontsize=11, fontweight='bold')
    ax.set_ylabel(f'{pname} Concentration', fontsize=9)
    if i >= 3:
        ax.set_xlabel('Visit Number (1 = Baseline, 6 = ~1 Year)', fontsize=9)
    ax.set_xticks(visits)
    ax.legend(title='Outcome', fontsize=8, title_fontsize=9, loc='upper right')
    ax.grid(False)

# Hide the 6th (empty) subplot
axes_flat[5].set_visible(False)

fig.suptitle('', fontsize=1)
fig.tight_layout(pad=2.0)
plt.savefig('longitudinal_trajectory_plots.png', dpi=300,
            bbox_inches='tight', facecolor='white')
plt.close()
print("Longitudinal trajectory plots saved to longitudinal_trajectory_plots.png")
