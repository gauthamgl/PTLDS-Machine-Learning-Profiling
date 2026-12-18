# Predictive Machine Learning Profiling for Post-Treatment Lyme Disease Syndrome (PTLDS)

A multi-omics machine learning and biomarker indexing pipeline that predicts Post-Treatment Lyme Disease Syndrome (PTLDS) risk from baseline acute-phase host cytokine profiles (`GSE84479`) and validates chronic immune rebound in longitudinal RNA-seq (`GSE77929`).

[**View the Research Poster (PDF)**](docs/PTLDS_MultiOmics_BRI_Poster.pdf) · [**View the Source**](https://github.com/gauthamgl/PTLDS-Machine-Learning-Profiling)

![PTLDS Research Poster Preview](assets/poster_preview.jpg)

## What it does

- **Baseline Proteomic Prognostic Modeling (`GSE84479`):** Maps future clinical outcomes back to acute-phase (Visit 1) serum cytokine profiles (`n = 64` binary discovery cohort: 54 Recovery, 10 PTLDS; `n = 75` three-group cohort including 24 Symptoms Only) across 64–65 immunological analytes.
- **Consensus Feature Selection:** Combines three distinct ranking methods inside the training pipeline — ANOVA F-test (`f_classif`), Mutual Information (`mutual_info_classif`), and L1-penalized `LassoCV` — retaining biomarkers ranked in the top 20 by at least 2 of 3 algorithms.
- **Blunted Response Index (BRI):** Operationalizes the "Blunted Acute Response" signature (PTLDS baseline deficits of `-54.1%` Ferritin, `-58.9%` IL-1ra, `-23.2%` SDF-1a, and `-20.4%` tPA) into a single interpretable ratio:

  $$\text{BRI} = \frac{\text{Ferritin} + \text{IL-1ra}}{\text{IL-1a} + \text{tPA} + \text{SDF-1a}}$$

- **Combined 6-Feature Classifier (`5 Biomarkers + BRI`):** Trains a class-balanced Random Forest across the five core markers (`Ferritin`, `SDF-1a`, `IL-1a`, `IL-1ra`, `tPA`) plus `BRI`, achieving a Stratified 5-Fold CV **Mean AUC of `0.812 ± 0.109`** (compared to `0.712 ± 0.119` for 1D `BRI`-only Logistic Regression and `0.771 ± 0.133` for the 5-feature Logistic Regression baseline).
- **Cross-Omics Longitudinal Validation (`GSE77929`):** Tracks PBMC transcriptomic trajectories across Acute (`V1`), 3–4 Weeks (`V2`), and 6 Months (`V5`) post-treatment, linking baseline protein suppression to compensatory chronic gene expression surges (`PLAT`, `IL1RN`, `IL1A`).

## Key Visuals

| Cross-Validated ROC & BRI Separation | Random Forest Risk Across 3 Clinical Groups |
| :---: | :---: |
| ![Cross-Validated ROC Curve and BRI Scatterplot](assets/figures/poster_plot3_roc_and_scatter.png) | ![ML Risk Distribution Across Recovery, Symptoms Only, and PTLDS](assets/figures/poster_ml_risk_distribution_professional.png) |

| Longitudinal Proteomic Trajectories (`GSE84479`) | Longitudinal Transcriptomic Trajectory (`GSE77929`) |
| :---: | :---: |
| ![6-Visit Proteomic Trajectories](assets/figures/longitudinal_trajectory_plots.png) | ![Longitudinal RNA-seq Fold Change](assets/figures/longitudinal_lines_all.png) |

## How it is structured

All core models apply median imputation (`SimpleImputer`), $\log_2(x + 1)$ variance-stabilizing transformation, and Z-score scaling (`StandardScaler`) fitted strictly inside each training split or cross-validation fold to prevent data leakage, paired with `class_weight='balanced'` to handle the 1:5.4 class imbalance.

- **Discovery & Ablation Pipelines:**
  - `ptlds_pipeline.py` — End-to-end discovery workflow: loads `GSE84479`, computes baseline group deficits, runs 3-way consensus selection, and evaluates Logistic Regression, Random Forest, and RBF SVM on a stratified 70/30 split.
  - `train_bri_model.py` — Evaluates the scalar `BRI` feature alone using Stratified 5-Fold CV (`AUC = 0.712 ± 0.119`).
  - `train_combined_model.py` — Evaluates the primary 6-feature space (`5 biomarkers + BRI`) using Stratified 5-Fold CV (`Random Forest AUC = 0.812 ± 0.109`).
  - `ensemble_models.py` — Benchmarks 9 classifiers (LR, RF, SVM, Soft Voting, Stacking, Gradient Boosting, AdaBoost, Bagging SVM, and 5-model Mega Voting).
  - `full_feature_comparison.py` — Compares Top-5 consensus features, all 64 analytes without selection, and leak-free per-fold consensus feature selection.
  - `balanced_subset_comparison.py` — Tests 1:1 balanced downsampling (`10 Recovery` vs `10 PTLDS`) to measure sensitivity to sample size versus class imbalance.
- **Publication & Multi-Omics Visualization:**
  - `generate_poster_plots.py` — Generates 600 DPI figures (`poster_plot1_pipeline.png`, `poster_plot2_rebound_chart.png`, `poster_plot3_roc_and_scatter.png`).
  - `plot_professional_poster.py` — Generates 600 DPI three-group plots (`Recovery`, `Symptoms Only`, `PTLDS`) resolved by each patient's final recorded visit (`poster_bri_vs_ml_professional.png`, `poster_ml_risk_distribution_professional.png`, `poster_bri_distribution_professional.png`).
  - `generate_longitudinal_trajectory_plots.py` — Plots 6-visit protein trajectories across `GSE84479` (`longitudinal_trajectory_plots.png`).
  - `generate_v2_plots.py` — Downloads `GSE77929` supplementary FPKM files from NCBI GEO and plots longitudinal gene trajectories (`longitudinal_lines_all.png`).

## Run locally

Requires Python 3.10+ (tested on Python 3.14 with `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, and `GEOparse`).

```bash
git clone https://github.com/gauthamgl/PTLDS-Machine-Learning-Profiling.git
cd PTLDS-Machine-Learning-Profiling
pip install -r requirements.txt
```

Run the primary discovery and BRI models (uses the cached `GSE84479` CSVs in `./data/` offline):

```bash
python3 ptlds_pipeline.py
python3 train_bri_model.py
python3 train_combined_model.py
```

Run the ensemble and ablation benchmarks:

```bash
python3 ensemble_models.py
python3 full_feature_comparison.py
python3 balanced_subset_comparison.py
```

Generate the 600 DPI poster figures and longitudinal multi-omics plots:

```bash
python3 generate_poster_plots.py
python3 plot_professional_poster.py
python3 generate_longitudinal_trajectory_plots.py
python3 generate_v2_plots.py   # requires internet access to NCBI GEO/FTP for GSE77929 FPKM files
```

### Runtime and network dependencies

- All `GSE84479` proteomic modeling and plotting scripts read `./data/GSE84479_expression_raw.csv` and `./data/GSE84479_metadata.csv` locally without network calls. If you delete those CSVs, `ptlds_pipeline.py` fetches `GSE84479` from NCBI GEO using `GEOparse`.
- `generate_v2_plots.py` requires outbound HTTPS access to `ftp.ncbi.nlm.nih.gov` / NCBI GEO to download `GSE77929` metadata and sample FPKM supplementary `.txt.gz` files.

## Project structure

```text
PTLDS-Machine-Learning-Profiling/
├── README.md
├── requirements.txt
├── .gitignore
├── ptlds_pipeline.py
├── train_bri_model.py
├── train_combined_model.py
├── ensemble_models.py
├── full_feature_comparison.py
├── balanced_subset_comparison.py
├── generate_poster_plots.py
├── plot_professional_poster.py
├── generate_longitudinal_trajectory_plots.py
├── generate_v2_plots.py
├── data/
│   ├── GSE84479_expression_raw.csv
│   └── GSE84479_metadata.csv
├── docs/
│   └── PTLDS_MultiOmics_BRI_Poster.pdf
└── assets/
    ├── poster_preview.jpg
    └── figures/
        ├── longitudinal_lines_all.png
        ├── longitudinal_trajectory_plots.png
        ├── poster_bri_vs_ml_professional.png
        ├── poster_ml_risk_distribution_professional.png
        ├── poster_plot2_rebound_chart.png
        └── poster_plot3_roc_and_scatter.png
```

## Authors, data sources, and licensing

- **Authors:** Gautham G L and Dr. Reshma S V, Department of Biotechnology, PES University, Bengaluru.
- **Public Datasets:**
  - **GSE84479** (Proteomic Discovery): Soloski et al. (2014), *PLoS ONE*; Aucott & Soloski (2016), *Clinical and Vaccine Immunology*.
  - **GSE77929** (Transcriptomic Validation): Bouquet et al. (2016), *mBio*.
- **License:** No open-source license file is currently included in this repository; reuse rights are not explicitly granted.
