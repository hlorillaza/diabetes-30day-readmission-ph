# diabetes-30day-readmission-ph
# Predicting 30-Day Diabetic Hospital Readmissions (Philippine Healthcare Context)

## 1. Clinical Problem & Local Relevance
Preventable 30-day hospital readmissions strain acute bed capacity, drive out-of-pocket costs, and complicate chronic disease continuity. In urban Philippine tertiary hospitals, diabetic discharges face polypharmacy confusion or fragmentation, non-adherence due to financial reaasons, outpatient attrition due to various factors, and transit barriers within the first 72 hours post-discharge.

This capstone builds a reproducible, machine learning pipeline to rank diabetic discharges into a resource-feasible Top-20% transitional care queue (e.g., 72-hour teleconsult check-in and medication reconciliation).

## 2. Dataset & Cohort Cleaning
* **Source:** UCI Diabetes 130-US Hospitals Dataset (1999–2008; 101,766 raw encounters, 71,518 unique patients, 50 features).
* **Leakage Prevention:** Removed terminal/hospice discharges (2,423 encounters) and kept only the first encounter per unique patient, eliminating duplication.
* **Final Clean Cohort:** 69,977 unique patients with an 8.98% baseline 30-day readmission rate.
* **Feature Engineering:** Mapped 700+ ICD-9 primary diagnoses (`diag_1`) into organ-system groups, preserved missing `A1Cresult` / `max_glu_serum` as `'Not_Measured'`, engineered prior utilization totals (`total_prior_visits`, `has_prior_inpatient`), medication titration counts (`num_med_changes`, `num_active_dm_meds`, `insulin_changed`), care intensity (`labs_per_day`), and routine discharge home (`discharged_to_home`). Capped upper-tail outliers above the 99th percentile (Winsorization) rather than dropping rows.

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

Out of every 1,000 diabetic patients discharged, about 90 return within 30 days (8.98% baseline). Flagging the highest-risk 20% (200 patients) catches about 30 of those returning patients (15.11% precision). If follow-up care prevents 25%–30% of those caught cases from coming back, the hospital avoids roughly 7.6–9.1 repeat stays per 1,000 discharges.

Because patient payment models differ by hospital type, this analysis separates costs into two tiers:

- **Public ward / basic case rate (₱35,000 per stay):** Uses an incremental cost of ₱500 per flagged patient** (₱100,000 total) given that government hospital OPD consultation is mostly free/ no patient out of pocket payment to MD, since doctor and nurse follow-up time is absorbed into existing shifts.
  - **Estimated net savings:** +₱164,000 to +₱217,000 (164%–217% return)
  - **Break-even:** Prevent ~3 repeat stays (9.5% success rate)
  - *Note: If a public ward funded a standalone ₱1,500/patient package (₱300,000 total) instead, it would sit near break-even (−₱36,000 to +₱17,000; 28.4% break-even), with freed-up bed capacity as the main benefit.*

- **Private Metro Manila tertiary hospital (₱60,000 per stay):** Uses a fully loaded package cost of ₱1,500 per flagged patient (₱300,000 total).
  - **Estimated net savings:** +₱153,000 to +₱244,000 (51%–81% return)
  - **Break-even:** Prevent 5 repeat stays (16.5% success rate)
    
## 5. Explainability & Algorithmic Fairness
- **Why the Model Flags Patients (Explainability):** Using `TreeSHAP` (a tool that shows which factors push a patient's risk score up or down), the top drivers of 30-day readmission were **discharge destination** (`discharged_to_home`), **prior hospital admissions** (`has_prior_inpatient`, `number_inpatient`, `total_prior_visits`), **age**, **length of stay**, and **number of coexisting conditions** (multimorbidity). Trend plots (`PDP/ICE`) confirmed that risk climbs steadily as prior inpatient stays increase from 0 to 3 or more. Because `TreeSHAP` gave more reliable, less noisy explanations for individual patients than `LIME`, it was chosen for the clinician-facing view.
- **Fairness Check Before Adjustments (`fairlearn`):**
  - *Quick guide:* The **Demographic Parity (DP) Ratio** checks whether groups are flagged at roughly similar rates (target: `0.80–1.25`). **Recall** is the share of actual readmissions the model catches; **precision** is the share of flagged patients who truly return.
  - **Gender:** Passes the target band (DP Ratio `0.8122`), with a modest gap in caught readmissions (`29.47%` for men vs. `37.31%` for women).
  - **Race:** The overall score (`0.5171`) looks skewed mainly because two groups had very few readmissions in the test set (`Asian`: 8; `Other`: 8). Comparing the two larger groups (`AfricanAmerican` vs. `Caucasian`), catch rates were close (`31.98%` vs. `34.47%` Recall), though `AfricanAmerican` patients were flagged less often (`0.742` selection ratio).
  - **Age Group:** Largest gap (DP Ratio `0.2098`). Patients **under 50** were flagged only `6.39%` of the time (catching `17.83%` of their readmissions), even though the model was **most accurate for them** when it did flag a case (`19.86%` precision).
- **Testing an Automated Fairness Fix (`ThresholdOptimizer`):** Tested across age groups on a separate hold-out split (`n = 6,998`) to avoid leaking test data. The fairness gap (**Equalized Odds Difference**) dropped by **54.2%** (`0.2693 → 0.1234`), **but** it created major trade-offs:
  - **Workload more than doubled:** Flagged discharges jumped from **`19.8%` to `45.3%`** (~`198` → `453` patients per 1,000 discharges).
  - **Costs surged:** Pushing enrollment to `453` patients per 1,000 discharges raises costs from **₱300,000 to ₱679,500** under the private tertiary full package (`₱1,500/patient`), or from **₱100,000 to ₱226,500** under the public-ward incremental cost (`₱500/patient`).
  - **Too many false alarms in younger patients:** Precision for the `Under 50` group fell from **`19.86%` to `7.02%`**.
  - **Decision:** Skip the automated adjustment. Keep the predictable **Top-20% queue** (`200` patients per 1,000) and give **clinicians a manual override** to add high-risk younger patients directly.

## 6. Key Limitations & Governance
1. **Outdated Treatment Data (1999–2008):** These records come from before newer diabetes medicines—such as SGLT2 inhibitors and GLP-1 receptor agonists—were in standard use. Before using this tool on real patients, a hospital must retest and adjust it on its own recent electronic medical records (EMR).
2. **Checking Fairness Locally:** Instead of relying on U.S. race categories, Philippine hospitals should check whether the model performs fairly across payment type (PhilHealth vs. HMO/private), geographic access to care, age, and sex.
3. **Supportive, Low-Risk Use Only:** A high risk score should only trigger extra help—such as a follow-up phone call or a medication review—while following Philippine data privacy rules. It must never be used to limit care or deny coverage.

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
