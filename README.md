# Blood Transcriptomics & Random Forest Biomarkers in Alzheimer's Disease

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **End-to-end, leakage-free machine learning and functional enrichment study evaluating whether whole-blood gene expression improves Alzheimer's disease (AD) vs. cognitively normal (CTL) classification across two independent microarray cohorts (`GSE63060` → `GSE63061`).**

<details>
<summary><strong>🇪🇸 Resumen Ejecutivo (Español)</strong></summary>

Este proyecto evalúa de forma rigurosa y libre de *data leakage* si añadir perfiles de expresión génica en sangre periférica (25.549 sondas medidas) mejora la clasificación de enfermedad de Alzheimer frente a controles usando únicamente variables clínicas.

- **Validación externa real:** entrenamiento y ajuste por validación cruzada estratificada (5-fold CV) en `GSE63060` (Illumina HT-12 v3, *n* = 249 AD+CTL) y evaluación bloqueada una sola vez en una cohorte independiente `GSE63061` (Illumina HT-12 v4, *n* = 273 AD+CTL).
- **Control estricto de sesgos:** corrección del efecto lote entre plataformas (`HT-12 v3` vs `v4`), imputación, escalado y selección de genes (`SelectKBest`) encapsulados dentro de `scikit-learn Pipeline` en cada pliegue de CV (con demostración cuantitativa de cómo seleccionar genes fuera de CV infla artificialmente el AUC en `+0.036`).
- **Resultados clave:** el modelo combinado (clínica + 10 genes) alcanza **0.802 AUC externo** (IC 95 % bootstrap: `0.747–0.852`), superando significativamente al modelo solo de genes (`+0.042`, *p* = `0.003`) y mostrando una mejora modesta no significativa frente a solo clínica (`+0.017`, *p* = `0.621`).
- **Biología y anotación funcional (`g:Profiler` + `STRING`):** los biomarcadores transcriptómicos se concentran de forma altamente significativa en **fosforilación oxidativa mitocondrial (KEGG:00190, *p* = 5.7 × 10⁻⁵)** y **subunidades ribosomales** (red STRING con 40 interacciones, *p* = `4.6 × 10⁻¹⁹`).

</details>

---

## Research Question & Study Design

Can whole-blood transcriptomics add reproducible diagnostic signal on top of standard clinical predictors when tested on an independent cohort measured on a different microarray platform?

| Cohort | NCBI GEO | Platform | Total Samples | AD vs. CTL Used | Role |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Discovery / Train** | `GSE63060` | Illumina HumanHT-12 v3 | 329 | 249 (145 AD / 104 CTL) | EDA, 5-fold Stratified CV, `GridSearchCV`, Youden threshold |
| **External Test** | `GSE63061` | Illumina HumanHT-12 v4 | 382 | 273 (139 AD / 134 CTL) | Locked one-shot external validation & 2,000-resample bootstrap |

### Methodological Safeguards
1. **Cross-platform batch correction:** Independent per-dataset z-scoring resolves the severe scale shift between HT-12 v3 and HT-12 v4 without using diagnosis labels (PCA verified before/after).
2. **Probe-table QC (`GPL10558`):** Cleaned `48,107` raw rows down to `25,549` measured probes, stripping Illumina technical controls (`phage_lambda_genome`, `thrB`).
3. **Zero selection leakage:** `SimpleImputer(strategy="median")`, `StandardScaler`, and `SelectKBest(f_classif)` are refit strictly inside each CV fold via `Pipeline` / `ColumnTransformer`. Selecting `k=1,000` outside CV artificially inflated AUC from **0.875 → 0.911** (`+0.036`).
4. **Uncertainty quantification:** Stratified 2,000-resample bootstrap on `GSE63061` for 95% CIs and paired AUC differences ($\Delta\text{AUC}$).
5. **Fair threshold calibration:** Out-of-fold Youden's $J$ threshold learned strictly on `GSE63060` resolves depth-1 stump probability compression in Model A (`Specificity: 0.127 → 0.627`).

---

## Key Results

### Cross-Validation vs. External Validation (`GSE63061`)

| Model Configuration | Best Tuned Hyperparameters | 5-Fold CV AUC (`GSE63060`) | External AUC (`GSE63061`) | 95% Bootstrap CI | External Acc. (`0.50` / Youden) | Sensitivity / Specificity (`0.50`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A: Clinical only** (7 vars) | `max_depth=1` | `0.791 ± 0.049` | **0.785** | `0.732 – 0.834` | `0.560` / **0.707** | `0.978` / `0.127` *(Youden: `0.784 / 0.627`)* |
| **B: Genes only** (25,549 probes) | `max_depth=None, k=20` | `0.882 ± 0.035` | **0.761** | `0.702 – 0.814` | `0.689` | `0.755` / `0.619` |
| **C: Clinical + Genes** | `max_depth=None, k=10` | `0.903 ± 0.028` | **0.802** | `0.747 – 0.852` | `0.707` / **0.736** | **0.770** / `0.642` *(Youden: `0.727 / 0.746`)* |

- **Paired external bootstrap tests (`n = 2,000`):**
  - $\Delta\text{AUC}(C - B) = +0.042$ (`95% CI: +0.014 to +0.073`, **$p = 0.003$**) → Clinical + genes significantly outperforms genes alone.
  - $\Delta\text{AUC}(C - A) = +0.017$ (`95% CI: -0.044 to +0.079`, $p = 0.621$) → Point-estimate gain over clinical variables alone, not statistically significant at this sample size.

---

## Visual Highlights

### 1. Cross-Platform Batch Effect Removal (`HT-12 v3` vs `HT-12 v4`)
![Batch Effect PCA](figures/fig2_batch_pca.png)

### 2. External ROC Curves & Generalisation Gap
![External ROC Curves](figures/fig3_roc.png)

### 3. Feature Importance (Impurity vs. External Permutation) & Functional Enrichment
Impurity importance in Random Forest favours continuous gene probes (84% share), whereas external permutation importance on `GSE63061` reveals binary `apoe4_carrier` as the single largest driver alongside mitochondrial complex I genes (`NDUFS5`, `NDUFA1`), `CETN2`, `education_years`, and `age`.

![Model C Feature Importance](figures/fig6_model_C_importance.png)

### 4. Biological Enrichment (`g:Profiler`) & PPI Network (`STRING`)
Live enrichment on Model B's top genes recovers **Oxidative phosphorylation (`KEGG:00190`, $p = 5.73 \times 10^{-5}$)**, **Electron transport chain OXPHOS (`WP:WP111`, $p = 1.12 \times 10^{-3}$)**, **Alzheimer disease (`KEGG:05010`, $p = 9.11 \times 10^{-3}$)**, and **ribosomal subunits (`GO:0044391`)**. Comparing univariate `SelectKBest` (40 STRING edges, PPI enrichment $p = 4.6 \times 10^{-19}$) against multivariate L1/LASSO (4 non-redundant genes, 0 edges) illustrates how correlated biological modules behave under different feature selection regimes.

![STRING PPI Network Model B](figures/string_model_B.png)

---

## Repository Structure

```text
ad-transcriptomics-rf-biomarkers/
├── ad_blood_transcriptomics_rf.ipynb   # End-to-end reproducible notebook (executed outputs included)
├── data/                               # GSE63060, GSE63061 clinical + expression matrices & GPL10558 map
├── figures/                            # All 9 publication-ready figures (PCA, ROC, importance, STRING, etc.)
├── results/                            # Exported CSV tables (CV, external metrics, bootstrap CIs, g:Profiler)
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
└── README.md
```

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Launch the reproducible notebook
jupyter notebook ad_blood_transcriptomics_rf.ipynb
```

Full end-to-end execution takes ~2–4 minutes using parallel `GridSearchCV` and pipeline caching.

---

## Honest Limitations & Biological Caveats
- **Bulk blood confounding:** Mitochondrial downregulation in whole blood (consistent with Lunnon et al., 2017) cannot separate intrinsic disease biology from peripheral immune cell-type composition shifts without CBC counts or computational deconvolution (e.g., CIBERSORTx).
- **Winner's curse & probe-level batch effects:** Selecting 10–20 genes out of 25,549 on $n=249$ explains the ~0.10 CV-to-external AUC drop (matching Sood et al., 2015).
- **Simulated clinical covariates:** Five of the seven clinical variables were course-simulated with stable cross-cohort effect sizes, which partly flatters Model A's near-zero CV-to-external gap.

## Credits & Role
Developed as the Final Project for *Machine Learning in Biotechnology* (Universidad Loyola Andalucía, 2026) in a two-person team:
- **Guillermo Merchán Pancorbo** *(Data & QC co-lead & Modelling lead)*: cohort alignment, cross-platform batch-effect analysis & PCA, leakage control demonstration, `scikit-learn` `Pipeline`/`ColumnTransformer` architecture, 5-fold stratified CV & `GridSearchCV` tuning, LASSO comparison, and out-of-fold Youden calibration.
- **Samuel Cabello** *(Data & QC co-lead & Interpretation lead)*: GPL10558 probe QC, clinical EDA, external ROC/bootstrap analysis, impurity/permutation interpretation, `g:Profiler` & `STRING` enrichment, and biological caveats.
