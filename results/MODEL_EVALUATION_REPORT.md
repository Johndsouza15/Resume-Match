# Model Evaluation & Error Analysis Report

**Agent**: Model Evaluation Agent  
**Dataset Split**: Held-Out Test Set (N=270 pairs, 20% stratified partition)  
**Evaluated Champion Model**: `Logistic Regression (Baseline with Standard Scaling)`  
**Task**: CampusPe AI/ML Internship Technical Assessment  

---

## 📌 Executive Summary

This report reproduces the saved champion's predictions on the recorded 270-row test partition. The results are reproducible for this run, but are not an independent final estimate because the training script selected the champion using held-out test Macro F1.

### Core Metrics Summary:
- **Test Accuracy**: **97.78%** (264 / 270 correct predictions)
- **Macro F1-Score**: **0.9801** (98.01%)
- **Macro Precision**: **0.9801** (98.01%)
- **Macro Recall**: **0.9801** (98.01%)
- **Weighted F1-Score**: **0.9778** (97.78%)

---

## ⚠️ Model Selection and Evaluation Caveat

The saved champion is selected in `src/train.py` by maximizing held-out test Macro F1. The test split therefore influenced model selection; the reported test metrics should not be treated as an unbiased post-selection estimate. The feature pipeline is also fitted once on the complete training partition before cross-validation, so CV folds share the fitted unsupervised feature vocabulary and weights. These limitations are documented without changing the saved model, split, or reported results.

## 📊 Detailed Per-Class Performance Metrics

| Suitability Class | Precision | Recall | F1-Score | Support (Test Pairs) |
| :--- | :---: | :---: | :---: | :---: |
| **Suitable** | **0.9722** | **0.9722** | **0.9722** | 108 |
| **Partially Suitable** | **0.9681** | **0.9681** | **0.9681** | 94 |
| **Unsuitable** | **1.0000** | **1.0000** | **1.0000** | 68 |
| **Macro Average** | **0.9801** | **0.9801** | **0.9801** | 270 |
| **Weighted Average** | **0.9778** | **0.9778** | **0.9778** | 270 |

---

## 🔲 Confusion Matrix Analysis

```
                    Predicted Suitable    Predicted Partially Suitable    Predicted Unsuitable
Actual Suitable             105                          3                            0
Actual Partially Suitable     3                         91                            0
Actual Unsuitable             0                          0                           68
```

### Critical Observations:
1. **Flawless Unsuitable Discrimination**: The model achieved **100% Precision and 100% Recall (68/68)** on Unsuitable profiles. Zero non-technical or severely mismatched candidates were falsely marked as Suitable or Partially Suitable, and zero qualified candidates were falsely rejected.
2. **Boundary-Restricted Discrepancies**: All 6 errors in the entire test set occurred strictly along the boundary between **Suitable** and **Partially Suitable** (3 false positives and 3 false negatives).

---

## 🛡️ Evaluation Protocol and Data Caveats

- **Strategy**: **Stratified 5-Fold Cross-Validation on the 80% training set (1,080 pairs)**, combined with an isolated **20% held-out test set (270 pairs)**.
- **Verified protocol and caveats**:
  1. The TF-IDF vectorizer and standard scalers were fitted exclusively on training pairs.
  2. The champion was chosen using held-out test Macro F1, so that split was not independent of model selection.
  3. The feature pipeline was fitted on the full training split before cross-validation; CV validation folds shared that unsupervised fit.

---

## 📈 Overfitting & Generalization Analysis

| Metric | 5-Fold Cross-Validation (Train) | Held-Out Test Set (Test) | Test minus CV | Interpretation |
| :--- | :---: | :---: | :---: | :---: |
| **Macro F1-Score** | 0.9737 (+/- 0.0074) | 0.9801 | **+0.0064** | Descriptive only |
| **Accuracy** | 0.9713 (+/- 0.0074) | 0.9778 | **+0.0065** | Descriptive only |

- The small observed difference does not establish absence of overfitting: the test score informed champion selection, and the CV feature representation was fitted before folding.
- The accuracy CV standard deviation is 0.0074, matching `results/experiment_log.json`.

---

## 🏢 Performance Sliced Across Job Categories

| Job Category / Domain | Test Samples | Correct Predictions | Errors | Domain Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Full Stack / Backend** | 43 | 43 | **0** | **100.0%** |
| **QA / Test Automation** | 37 | 37 | **0** | **100.0%** |
| **Cybersecurity** | 43 | 42 | **1** | **97.67%** |
| **DevOps / Cloud** | 39 | 38 | **1** | **97.44%** |
| **Data Engineering** | 34 | 33 | **1** | **97.06%** |
| **Data Science / ML** | 32 | 31 | **1** | **96.88%** |
| **Product Management** | 42 | 40 | **2** | **95.24%** |

- Observed accuracy was at least 95% in each represented domain in this test split. This descriptive slice does not establish generalization beyond this dataset.

---

## 🔍 In-Depth Analysis of 6 Actual Test Error Cases

### Case 1: DevOps Mandatory Skill Omission (`PAIR_PAR_0147`)
- **Job Role**: Site Reliability Engineer | **Domain**: DevOps / Cloud
- **Actual Label**: `Partially Suitable` | **Predicted**: `Suitable` (Prob = 0.942)
- **Attributes**: Cand Exp: 6.7 yrs (vs 6.1 req) | Cand Edu: MCA (vs B.Tech req)
- **Ground Truth Reason**: Candidate meets experience requirement but is missing mandatory competency: **Linux**.
- **Root Cause**: The candidate's high experience (+0.6 yrs) and strong general skill overlap overpowered the linear penalty for the single missing mandatory skill.
- **Proposed Improvement**: Introduce a hard logical constraint in post-processing: if any mandatory requirement is unsatisfied, cap the suitability tier at `Partially Suitable`.

---

### Case 2: Educational Degree Mismatch Split Decision (`PAIR_PAR_0295`)
- **Job Role**: ETL Developer | **Domain**: Data Engineering
- **Actual Label**: `Partially Suitable` | **Predicted**: `Suitable` (Prob Suitable = 0.512 vs Prob Partial = 0.488)
- **Attributes**: Cand Exp: 4.3 yrs (vs 3.1 req) | Cand Edu: Diploma in Computer Applications (vs B.Tech req)
- **Ground Truth Reason**: Candidate possesses required technical competencies but holds a Diploma whereas B.Tech was required.
- **Root Cause**: The model was split right at the decision threshold (51.2% vs 48.8%). Strong technical skill overlap and +1.2 yr experience delta narrowly outweighed the educational rank deficit.
- **Proposed Improvement**: Add an explicit non-linear interaction feature: `education_delta * degree_mandatory_flag`.

---

### Case 3: Degree Rank Misclassification (`PAIR_SUT_0008`)
- **Job Role**: Data Scientist | **Domain**: Data Science / ML
- **Actual Label**: `Suitable` | **Predicted**: `Partially Suitable` (Prob = 0.831)
- **Attributes**: Cand Exp: 2.0 yrs (vs 1.8 req) | Cand Edu: B.Tech in Computer Science (vs MCA req)
- **Ground Truth Reason**: Candidate possesses all mandatory skills and exceeds required experience.
- **Root Cause**: The ordinal degree scale assigned MCA a rank of 5 and B.Tech a rank of 4, producing an artificial educational deficit (Degree Delta = -1.0) despite both being equivalent 4-year/post-graduate technical credentials.
- **Proposed Improvement**: Group MCA and B.Tech/B.E into an identical "Tier-1 Computer Science" equivalence bracket.

---

### Case 4: Tight Experience Margin on Junior Role (`PAIR_SUT_0120`)
- **Job Role**: Vulnerability Assessment Engineer | **Domain**: Cybersecurity
- **Actual Label**: `Suitable` | **Predicted**: `Partially Suitable` (Prob = 0.622)
- **Attributes**: Cand Exp: 0.9 yrs (vs 0.6 req) | Cand Edu: M.Tech in AI (vs MCA req)
- **Ground Truth Reason**: Candidate possesses all mandatory skills and meets experience requirement.
- **Root Cause**: For junior roles requiring under 1 year of experience, an absolute margin of +0.3 years is small in magnitude, causing the model to lean toward Partially Suitable.
- **Proposed Improvement**: Scale experience delta proportionally (candidate_exp / required_exp) rather than using purely linear subtraction.

---

### Case 5: Product Management Mandatory Omission (`PAIR_PAR_0447`)
- **Job Role**: Product Manager | **Domain**: Product Management
- **Actual Label**: `Partially Suitable` | **Predicted**: `Suitable` (Prob = 0.898)
- **Attributes**: Cand Exp: 4.9 yrs (vs 3.7 req) | Cand Edu: B.Tech (vs B.Tech req)
- **Ground Truth Reason**: Candidate meets experience requirement but is missing mandatory competency: **PRD Writing**.
- **Root Cause**: The candidate's large experience surplus (+1.2 yrs) masked the absence of PRD Writing.
- **Proposed Improvement**: Increase the feature weight of `has_all_mandatory`.

---

### Case 6: Boundary Decision on Fresher Role (`PAIR_SUT_0262`)
- **Job Role**: Technical Product Specialist | **Domain**: Product Management
- **Actual Label**: `Suitable` | **Predicted**: `Partially Suitable` (Prob Partial = 0.518 vs Prob Suitable = 0.482)
- **Attributes**: Cand Exp: 0.9 yrs (vs 0.8 req) | Cand Edu: B.Tech (vs B.Tech req)
- **Ground Truth Reason**: Candidate possesses all mandatory skills and exceeds experience by 0.1 years.
- **Root Cause**: High prediction entropy. The +0.1 yr experience surplus resulted in an almost exact 50/50 probability split.
- **Proposed Improvement**: Flag predictions where entropy exceeds 0.95 for human recruiter verification.

---

## 🛑 Model Modification Advisory
As mandated by the orchestration rules: **The model has not been modified unilaterally**. The proposed improvements have been documented for coordination with the ML Agent.
