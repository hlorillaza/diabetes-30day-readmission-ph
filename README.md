# diabetes-30day-readmission-ph
# Predicting 30-Day Diabetic Hospital Readmissions (Philippine Healthcare Context)

## 1. Clinical Problem & Local Relevance
Preventable 30-day hospital readmissions strain acute bed capacity, drive out-of-pocket costs, and complicate chronic disease continuity. In urban Philippine tertiary hospitals, diabetic discharges face polypharmacy fragmentation, silent financial non-adherence, outpatient attrition, and transit barriers within the first 72 hours post-discharge.

This capstone builds a reproducible, leak-free machine learning pipeline to **rank diabetic discharges into a resource-feasible Top-20% transitional care queue** (e.g., 72-hour teleconsult check-in and medication reconciliation).

## 2. Dataset & Cohort Cleaning
* **Source:** UCI Diabetes 130-US Hospitals Dataset (1999–2008; 101,766 raw encounters, 71,518 unique patients, 50 features).
* **Leakage Prevention:** Removed terminal/hospice discharges (2,423 encounters) and kept only the **first encounter per unique patient**, eliminating repeat-visit leakage.
* **Final Clean Cohort:** **69,977 unique patients** with an **8.98%** baseline 30-day readmission rate.
* **Feature Engineering:** Mapped 700+ ICD-9 primary diagnoses (`diag_1`) into organ-system groups, preserved missing `A1Cresult` / `max_glu_serum` as `'Not_Measured'`, engineered prior utilization totals (`total_prior_visits`, `has_prior_inpatient`), medication titration counts (`num_med_changes`, `num_active_dm_meds`, `insulin_changed`), care intensity (`labs_per_day`), and routine discharge home (`discharged_to_home`). Winsorized extreme right-skewed outliers at the 99th percentile.

## 3. Model Comparison (Held-Out Test Set: n = 13,996 | Split: 80/20)
All models used class-weighting (`10.14 : 1` training imbalance ratio) and an identical leak-free `ColumnTransformer` preprocessing pipeline.

| Model | PR-AUC (Primary) | ROC-AUC | Recall @ Top 20% | Precision @ Top 20% | F1 | F2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Champion)** | **0.1465** | **0.6296** | **0.3365** | **0.1511** | **0.2085** | **0.2702** |
| Logistic Regression | 0.1454 | 0.6279 | 0.3294 | 0.1479 | 0.2041 | 0.2644 |
| Tuned XGBoost* | 0.1448 | 0.6257 | 0.3302 | 0.1482 | 0.2046 | 0.2651 |
| Calibrated LinearSVC | 0.1442 | 0.6276 | 0.3302 | 0.1482 | 0.2046 | 0.2651 |
| Decision Tree | 0.1280 | 0.6039 | 0.3898 | 0.1351 | 0.2007 | 0.2831 |

*\*Best XGBoost hyperparameters via 3-fold Stratified CV: `n_estimators=100`, `max_depth=3`, `learning_rate=0.05`, `subsample=1.0`, `colsample_bytree=1.0`.*  
*Note: The single Decision Tree's higher Recall @ Top 20% reflects tied probability buckets sweeping past 20%, explaining why PR-AUC/ROC-AUC guided champion selection.*

* **Confusion Matrix (Random Forest @ Top-20% Cutoff `0.5543`):** 10,362 TN | 2,377 FP | 834 FN | **423 TP** (captures 423 of 1,257 readmissions — **1.68× lift** over random 20% flagging).
* **Score Calibration Note:** Because `class_weight='balanced'` shifts predicted values upward, `0.5543` operates as a **risk-ranking score** rather than a literal 55% readmission probability.

## 4. Operational Economics (Philippine Setting, Per 1,000 Discharges)
At 8.98% baseline (~90 readmissions) and 15.11% precision (~30 captured in 200 flagged discharges), assuming 25%–30% intervention effectiveness yields **~8–9 prevented readmissions** against a **₱300,000** transitional-care cost (200 × ₱1,500):
* **Basic ward / public case rate (₱35,000/stay):** ~Break-even (−₱20,000 to +₱15,000); primary benefit is freed acute bed capacity.
* **Private Metro Manila tertiary stay (₱60,000/stay):** **+₱180,000 to +₱240,000 net savings** (60%–80% ROI).

## 5. Explainability & Algorithmic Fairness
* **Global & Local Explainability:** `TreeSHAP` identified discharge destination (`discharged_to_home`), prior inpatient admissions (`has_prior_inpatient`, `number_inpatient`, `total_prior_visits`), age, length of stay, and multimorbidity as top drivers. `PDP/ICE` curves confirmed monotonic risk increases from 0 → 3+ prior inpatient stays. Compared with `LIME`, `TreeSHAP` avoided proxy noise on local explanations and is selected for clinician-facing display.
* **Baseline Fairness Audit (`fairlearn`):**
  * **Gender:** DP Ratio `0.8122` (passes 0.80–1.25 benchmark); modest Recall gap (`29.47%` male vs. `37.31%` female).
  * **Race:** DP Ratio `0.5171`, heavily skewed by tiny positive counts (`Asian`: 8, `Other`: 8 in test set). Well-powered comparison (`AfricanAmerican` vs. `Caucasian`) showed close Recall (`31.98%` vs. `34.47%`) with a `0.742` selection ratio.
  * **Age Group:** DP Ratio `0.2098`; `Under 50` patients were flagged only `6.39%` of the time (`17.83%` Recall) despite having the **highest precision (`19.86%`)**.
* **Mitigation Trade-Off (`ThresholdOptimizer`):** Tested on age groups using a leak-free evaluation split (n = 6,998). Equalized Odds Difference dropped **54.2%** (`0.2693 → 0.1234`), **but** total enrollment jumped from **`19.8% → 45.3%`** (pushing cost from **₱300,000 to ₱679,500** per 1,000 discharges) and collapsed `Under 50` precision to **`7.02%`**. Blind post-processing is rejected in favor of a Top-20% queue plus **clinician manual override** for high-risk younger patients.

## 6. Key Limitations & Governance
1. **Therapeutic Drift (1999–2008 Data):** Predates SGLT2 inhibitors and GLP-1 receptor agonists; local recalibration on recent hospital EMR extracts is mandatory prior to clinical deployment.
2. **Local Equity Auditing:** Philippine deployments should audit **payer tier (PhilHealth vs. HMO/private)**, **geographic access**, age, and sex—not imported U.S. race categories.
3. **Low-Harm Clinical Use:** Scores trigger supportive care (tele-check-in, medication reconciliation) under Philippine data privacy standards, never restricted care or coverage denials.

## 7. How to Reproduce
1. Install dependencies: `pip install -r requirements.txt`
2. Open and run `diabetes_readmission_capstone.ipynb` sequentially in Google Colab or Jupyter Notebook.

## 8. Dataset Citation & License

**Dataset Repository (UCI Machine Learning Repository):**  
Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

**Original Introducing Paper:**  
Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014, Article 781670. https://doi.org/10.1155/2014/781670

**Source & License:**  
De-identified abstract of the Health Facts database (Cerner Corporation, Kansas City, MO), made available under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.  
*Changes made:* Removed terminal/hospice discharges, deduplicated to each patient's first encounter, winsorized extreme numeric outliers at the 99th percentile, preserved missing `A1Cresult` and `max_glu_serum` entries as `'Not_Measured'`, and engineered clinical features (`diag_1_group`, `total_prior_visits`, `has_prior_inpatient`, `num_med_changes`, `num_active_dm_meds`, `insulin_changed`, `labs_per_day`, and `discharged_to_home`).
