import GEOparse
import urllib.request, gzip, io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("Downloading GEO data...")
gse = GEOparse.get_GEO(geo='GSE77929', destdir='./data/', silent=True)
meta = gse.phenotype_data
time_col = 'characteristics_ch1.2.time'

samples = {}
for gsm_id, row in meta.iterrows():
    url = row['supplementary_file_1'].replace('ftp://', 'https://')
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = gzip.decompress(resp.read())
            df = pd.read_csv(io.BytesIO(data), sep='\t')
            gene_fpkm = df.groupby('gene_short_name')['FPKM'].max()
            samples[gsm_id] = gene_fpkm
    except Exception as e:
        print(f"Error {gsm_id}: {e}")

expr = pd.DataFrame(samples)

visit_map = {}
for gsm_id, row in meta.iterrows():
    time = str(row[time_col])
    if 'pre-treatment' in time: visit_map[gsm_id] = 'V1'
    elif 'V2' in time: visit_map[gsm_id] = 'V2'
    elif '6 months' in time: visit_map[gsm_id] = 'V5'

genes = {
    'Ferritin (FTL/FTH1)': ['FTL', 'FTH1'],
    'IL-1ra (IL1RN)': ['IL1RN'],
    'SDF-1a (CXCL12)': ['CXCL12'],
    'IL-1a (IL1A)': ['IL1A'],
    'tPA (PLAT)': ['PLAT']
}

timepoints = ['Acute (V1)', '3-4 Weeks (V2)', '6 Months (V5)']
time_keys = ['V1', 'V2', 'V5']

fig, ax = plt.subplots(figsize=(10, 7))
colors = ['#e74c3c', '#3498db', '#f1c40f', '#e67e22', '#9b59b6']

for i, (label, gene_list) in enumerate(genes.items()):
    means = []
    for tk in time_keys:
        cols = [s for s,v in visit_map.items() if v==tk and s in expr.columns]
        val = 0
        count = 0
        for g in gene_list:
            if g in expr.index:
                v_mean = np.nanmean(expr.loc[g, cols].values.astype(float))
                val += v_mean
                count += 1
        means.append(val/count if count > 0 else np.nan)
    
    # Calculate fold change relative to V1
    if not np.isnan(means[0]) and means[0] > 0:
        fold_change = [m / means[0] for m in means]
    else:
        fold_change = [np.nan, np.nan, np.nan]
    
    ax.plot(timepoints, fold_change, marker='o', markersize=10, linewidth=3, color=colors[i], label=label)
    
    # Annotate V5
    if not np.isnan(fold_change[-1]):
        ax.annotate(f"{fold_change[-1]:.1f}x", 
                    xy=(2, fold_change[-1]), 
                    xytext=(-20, 10), 
                    textcoords='offset points', 
                    weight='bold', 
                    color=colors[i])

ax.set_ylabel('Relative Expression (Fold Change vs Acute)')
ax.set_title('Longitudinal Transcriptomic Trajectory (GSE77929)', pad=20, weight='bold')
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

fig.tight_layout()
plt.savefig('longitudinal_lines_all.png', dpi=300)
plt.close()
print("Updated Line plot generated.")
