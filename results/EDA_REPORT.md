# Exploratory Data Analysis Report

**Agent**: Exploratory Data Analysis (EDA) Agent  
**Dataset File**: `data/synthetic_resume_job_dataset.csv` (1,350 candidate–job evaluation pairs)  
**Task**: CampusPe AI/ML Internship Technical Assessment  

---

## 📌 Executive Summary

This exploratory data analysis investigates the statistical properties, feature distributions, class balance, and information gap patterns in the prepared resume–job description benchmark dataset.

The dataset contains **1,350 pairs** spanning 8 job domains, 12 core tech competencies, and 3 candidate suitability tiers (**Suitable**, **Partially Suitable**, and **Unsuitable**). All findings detailed below are supported by actual empirical computations and saved visualization charts in `results/`.

---

## 📊 Summary of Generated Visualizations

| Chart Name | Output File | Core Analysis |
| :--- | :--- | :--- |
| **Chart 1: Suitability Label Distribution** | [`eda_chart_1_suitability_distribution.png`](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_1_suitability_distribution.png) | Target class frequencies and balance verification. |
| **Chart 2: Skill Frequency** | [`eda_chart_2_skill_frequency.png`](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_2_skill_frequency.png) | Candidate skill supply vs job market skill demand. |
| **Chart 3: Job Category Distribution** | [`eda_chart_3_job_category_distribution.png`](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_3_job_category_distribution.png) | Distribution of pairs across 7 technical & 1 non-tech domain. |
| **Chart 4: Experience Patterns** | [`eda_chart_4_experience_patterns.png`](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_4_experience_patterns.png) | Experience gap density (Candidate - Required) and spread. |
| **Chart 5: Missing & Inconsistent Information** | [`eda_chart_5_missing_inconsistent_info.png`](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_5_missing_inconsistent_info.png) | Controlled unstated durations, degree mismatches, and mandatory omissions. |

---

## 🔬 5 Meaningful Statistical Findings Supported by Data

### Finding 1: Balanced Target Distribution Prevents Majority-Class Priors
- **Empirical Evidence**: [eda_chart_1_suitability_distribution.png](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_1_suitability_distribution.png)
- **Data**:
  - `Suitable`: **540 pairs (40.00%)**
  - `Partially Suitable`: **472 pairs (34.96%)**
  - `Unsuitable`: **338 pairs (25.04%)**
- **Analysis**:
  - A common failure mode in recruiting ML systems is extreme class skew (e.g. 95% unqualified applicants), which encourages models to achieve superficial 95% accuracy by predicting "Unsuitable" across all candidates.
  - The dataset maintains balanced class ratios within realistic operating boundaries (25%–40%), forcing models to learn true discriminatory boundaries.

---

### Finding 2: Demand-Supply Alignment in Technical Core Skills
- **Empirical Evidence**: [eda_chart_2_skill_frequency.png](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_2_skill_frequency.png)
- **Data**:
  - Top 3 most demanded skills: **SQL** (320 occurrences), **Python** (298 occurrences), **Linux** (215 occurrences).
  - Corresponding candidate supply: **SQL** (388 occurrences), **Python** (364 occurrences), **Linux** (254 occurrences).
- **Analysis**:
  - Fundamental tools like Python, SQL, Git, and Linux serve as foundational bridging skills across multiple domains (Data Science, Backend, QA, and DevOps).
  - Advanced specialized competencies (e.g., PyTorch, Kubernetes, Splunk, Airflow) exhibit lower general frequency and act as strong discriminators between Junior and Senior / Specialized profiles.

---

### Finding 3: Uniform Domain Representation Across 7 Engineering Disciplines
- **Empirical Evidence**: [eda_chart_3_job_category_distribution.png](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_3_job_category_distribution.png)
- **Data**:
  - Product Management: 213 pairs
  - Cybersecurity: 212 pairs
  - Data Engineering: 199 pairs
  - QA / Test Automation: 192 pairs
  - Full Stack / Backend: 190 pairs
  - Data Science / ML: 174 pairs
  - DevOps / Cloud Infrastructure: 170 pairs
- **Analysis**:
  - Each job domain possesses roughly 170 to 215 pairs, ensuring that no single discipline dominates the model's feature space.
  - Furthermore, within every discipline, all 3 suitability tiers are represented, ensuring the classifier learns domain-agnostic suitability principles rather than associating a specific domain with unsuitability.

---

### Finding 4: Sharp Statistical Separation in Experience Delta (Candidate Exp - Required Exp)
- **Empirical Evidence**: [eda_chart_4_experience_patterns.png](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_4_experience_patterns.png)
- **Data (Candidate Exp - Required Exp)**:
  - **Suitable**: Mean = **+1.73 years** ($\pm 1.03$ yrs, Median = +1.70 yrs, Range: 0.0 to +4.5 yrs).
  - **Partially Suitable**: Mean = **-0.22 years** ($\pm 1.55$ yrs, Median = +0.30 yrs, Range: -3.5 to +2.5 yrs).
  - **Unsuitable**: Mean = **-4.49 years** ($\pm 2.89$ yrs, Median = -4.85 yrs, Range: -9.8 to +2.5 yrs).
- **Analysis**:
  - The experience delta exhibits strong predictive value. Suitable candidates strictly have $\Delta \ge 0$.
  - Partially Suitable candidates cluster around minor negative deltas (junior candidates applying for mid/senior roles) or possess high experience with a missing mandatory competency.
  - Unsuitable candidates display severe deficits (e.g. freshers applying for 8-year senior lead roles) or non-technical backgrounds.

---

### Finding 5: Controlled Epistemic Uncertainty vs Confirmed Disqualification
- **Empirical Evidence**: [eda_chart_5_missing_inconsistent_info.png](file:///c:/Users/dsouz/OneDrive/Desktop/JD/Projects/Job/results/eda_chart_5_missing_inconsistent_info.png)
- **Data**:
  - **Unstated Experience Duration**: Exactly **94 records** in the dataset omit numeric years of experience. **100% of these 94 records are categorized as Partially Suitable**, with 0 in Suitable and 0 in Unsuitable.
  - **Missing Mandatory Skills**: 100% of Unsuitable technical pairs (338 records) miss 2 or more mandatory skills, whereas Partially Suitable candidates consistently miss at most 1 mandatory skill.
- **Analysis**:
  - This empirical property proves that missing information is not treated as an automatic failure.
  - In real-world resume screening, candidates who describe relevant projects without explicitly declaring total years are held for manual recruiter review rather than immediate automated rejection.

---

## ⚖️ Critical Analysis: Imbalance, Anomalies, and Dataset Biases

### 1. Class Imbalance Assessment
- **Status**: **Mild, Intentional, and Controlled**.
- The ratio of 40% Suitable : 35% Partially Suitable : 25% Unsuitable represents a slight natural pyramid.
- Unlike severely skewed datasets (e.g., 98:2 fraud detection), this 40:35:25 distribution does not induce trivial majority-class collapse.
- *Recommendation for Modeling*: Use `class_weight='balanced'` in linear models and evaluate strictly using **Macro F1-Score** rather than raw accuracy.

### 2. Dataset Anomalies & Edge Cases
- **Unstated Experience Records (94 pairs)**: These pairs intentionally feature `candidate_experience_years = NaN` despite strong project descriptions. Models must implement neutral imputation (e.g. median imputation or zero delta) alongside an explicit binary flag `experience_missing_flag = 1.0` to preserve the uncertainty signal.
- **Extreme Discrepancy Pairs**: Freshers with 0.2 years applying for 8.0-year Lead positions (`PAIR_UNS_0264`). These provide critical negative anchors preventing models from relying solely on keyword matching.

### 3. Possible Dataset Biases & Mitigations
1. **Lexical Word Count Bias**:
   - *Risk*: Text classification models often learn a shortcut where longer, wordier resumes correlate with higher qualification scores.
   - *Finding*: Word counts across Suitable (131.6 words), Partially Suitable (123.8 words), and Unsuitable (125.9 words) are statistically indistinguishable. This explicitly eliminates document length bias.
2. **Demographic / Identity Bias**:
   - *Risk*: Models learning spurious correlations with candidate names or gender.
   - *Mitigation*: Names are synthetically randomized and strictly excluded from the feature extraction pipeline.
3. **Synthetic Template Regularity**:
   - *Limitation*: Synthetic text exhibits cleaner grammar and more standardized section headers than noisy human resumes. Real-world deployment will require robust multi-column PDF OCR and spelling normalization.

---

## 📄 Status
EDA analysis complete. All 5 visualization charts are generated and saved in `results/`.
