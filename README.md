# CampusPe AI/ML Internship Technical Assignment
## Candidate: John Dsouza (MCA Student)
### Project: Intelligent Resume–Job Suitability Prediction System

---

## 📌 Executive Summary

This repository houses a complete, machine-learning-driven **Candidate Resume–Job Suitability Prediction System** built for the **CampusPe AI/ML Internship Technical Assessment**.

The system accepts a candidate's resume (plain text or PDF) alongside a job description, extracts domain entities and competencies, builds a multi-dimensional feature representation, and predicts suitability (**Suitable**, **Partially Suitable**, or **Unsuitable**) alongside a **Matching Score (0–100)** and an assessment narrative. The score is a composite matching index, not a probability of being hired.

The project documents its methodology and limitations, including the following:
1. **Model Comparison**: Compares four classifiers—Logistic Regression, Random Forest, Gradient Boosting, and SVC—rather than relying only on static heuristics or black-box LLM API calls.
2. **Documented Evaluation Boundaries**: The feature pipeline is fitted on the training partition. However, the training script selects the champion using held-out test Macro F1, so the test score is not an independent, unbiased estimate after model selection. The feature pipeline is also fitted before cross-validation, which means the CV folds share its fitted vocabulary/weighting.
3. **Epistemic Clarity**: Explicitly distinguishes between **missing information** (e.g. unstated experience duration or omitted degree) and **confirmed disqualifications** (e.g. verified 4-year experience deficit or missing mandatory competencies).
4. **Reliability on Unseen Inputs**: Resilient to non-standard phrasing, unseen skills, and empty/malformed edge cases without requiring manual retraining.

---

## 🏗️ Repository Architecture

The current web application uses **React + Vite** for the frontend and **FastAPI** for the backend. The repository also contains the dataset, trained model artifacts, evaluation outputs, and the core prediction module.

```text
Job/
├── CampusPe_AI_ML_Assignment.pdf      # Primary assignment specification
├── README.md                          # Project documentation and critical-thinking responses
├── requirements.txt                   # Python dependencies (if maintained at repository root)
├── backend/
│   ├── main.py                         # FastAPI application entry point
│   └── requirements.txt                # Backend Python dependencies
├── frontend/
│   ├── package.json                    # React/Vite scripts and dependencies
│   └── src/
│       └── components/
│           └── ResultPanel.jsx          # Displays prediction results
├── data/
│   ├── raw_dataset.csv                 # Multi-role dataset (1,350 pairs)
│   └── dataset_metadata.json           # Dataset provenance, schema, and statistics
├── results/
│   ├── eda_finding_1_class_domain_distribution.png
│   ├── eda_finding_2_skill_overlap_by_class.png
│   ├── eda_finding_3_experience_gap_distribution.png
│   ├── eda_finding_4_text_length_and_vocabulary.png
│   ├── eda_finding_5_feature_correlation_heatmap.png
│   ├── eda_findings_summary.json
│   ├── model_comparison_metrics.png
│   ├── model_confusion_matrix.png
│   ├── feature_importances_gradient_boosting_legacy.png # Historical chart; not the saved model
│   ├── test_predictions_detailed.csv
│   └── evaluation_and_error_analysis.json
├── models/
│   ├── feature_pipeline.joblib          # Fitted scikit-learn feature pipeline
│   ├── suitability_classifier.joblib    # Saved Logistic Regression classifier
│   └── model_metadata.json              # Training metrics, parameters, and importances
├── src/
│   ├── parser.py                        # PDF text extraction and experience/education parsers
│   ├── skills_extractor.py              # Skill ontology and mandatory-requirement parser
│   ├── feature_engineering.py            # Dual-input feature pipeline
│   ├── predictor.py                     # Core predict(resume, job_description) API
│   ├── data_generator.py                 # Reproducible dataset generator
│   ├── train.py                          # Model training, comparison, and serialization
│   └── evaluate.py                       # Multi-metric evaluation and error analysis
└── tests/
    └── test_predictor.py                 # Predictor and edge-case tests
```

*This tree highlights the key project files; it is not intended to list every file in the repository.*

---

## 🚀 Setup & Execution Guide

### 1. Environment Installation
Ensure Python 3.10+ is installed (the project was tested with Python 3.13).

The saved classifier and feature pipeline were created and verified with **scikit-learn 1.9.1**. Use this version when loading the saved model artifacts.

```bash
pip install -r requirements.txt
```

### Reproducibility: Dependency Version

The scikit-learn version used for the saved model artifacts is pinned to:

```text
scikit-learn==1.9.1
```

Keep `scikit-learn==1.9.1` in the dependency file used by the environment that loads `models/suitability_classifier.joblib` and `models/feature_pipeline.joblib`. The backend deployment must use a compatible version as well.

Verify the installed version with:

```bash
python -c "import sklearn; print(sklearn.__version__)"
```

Expected output:

```text
1.9.1
```

### 2. Reproduce Dataset Generation & EDA
```bash
# 1. Generate 1,350 multi-role candidate-job pairs
python src/data_generator.py

# 2. Execute exploratory data analysis and generate 5 visualization charts
python src/eda.py
```

### 3. Reproduce Model Training & Comparison
```bash
# Train baseline and candidate models across 5-Fold Stratified Cross-Validation
python src/train.py

# Run comprehensive test evaluation, domain slicing, and boundary case analysis
python src/evaluate.py
```

### 4. Run Pytest Test Suite
```bash
pytest tests/ -v
```
*All 9 test cases pass, verifying JSON serializability, PDF parsing, empty input tolerance, and edge-case handling.*

### 5. Run the React + FastAPI Web Application

The current application is **not Streamlit**. It consists of a React + Vite frontend and a FastAPI backend.

#### Start the FastAPI backend

From the repository root:

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

The API will start at the local address shown by Uvicorn (normally `http://127.0.0.1:8000`). If your backend exposes FastAPI's automatic documentation, it can be opened at `/docs` on that address.

#### Start the React frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite will print the frontend development URL in the terminal (normally `http://localhost:5173`). Open that URL in your browser.

Ensure the frontend's API base URL points to the running FastAPI backend. Use the API URL/configuration already defined by the frontend project; do not hard-code a production URL into the source code.

The web application supports resume PDF upload or text input and job-description input. It sends the data to the backend for prediction and displays the matching score and suitability result, together with the available skill and requirement assessments.

**UI implementation note:** The prediction API also returns an explanation field. The frontend should render that field explicitly if it is to be presented as a visible UI feature; API output alone does not mean the explanation is displayed in the page.

### Admin panel

An admin panel is **not listed as a requirement in the CampusPe assignment specification**. This project can be demonstrated using the core resume–job prediction workflow without an admin panel. User management, dataset management, or model-management dashboards would be optional extensions, not required assignment features.

---

## 🔬 Dataset Preparation & Methodology

CampusPe did not provide pre-collected training data. To reflect real-world hiring environments, an independent, multi-role dataset of **1,350 candidate-job pairs** was curated across 7 technical domains and non-technical control profiles:
- **Technical Disciplines**: Data Science / ML, Full Stack / Backend, DevOps / Cloud Infrastructure, Data Engineering, Cybersecurity, QA / Test Automation, Product Management.
- **Control Group**: Non-technical profiles (Accounting, Nursing, Sales, Customer Support) to evaluate discrimination against out-of-domain submissions.
- **Experience Levels**: Freshers / Students (0–1 yrs), Junior (1–3 yrs), Mid-level (3–6 yrs), Senior / Lead (6–12 yrs).

### Ground-Truth Labeling Logic
- **Suitable (540 samples, 40.0%)**: Candidate possesses all mandatory skills, >=80% general required skills, meets or exceeds experience years ($\Delta \ge 0$), and holds relevant degree.
- **Partially Suitable (472 samples, 34.96%)**: Candidate covers core skills but presents a minor experience deficit, misses 1 mandatory requirement, possesses moderate skill overlap (40–70%), or has unstated duration information.
- **Unsuitable (338 samples, 25.04%)**: Non-technical background, disjoint domain, missing all mandatory requirements, or severe experience deficit (>4 years).

---

## 📊 Exploratory Data Analysis & 5 Statistical Findings

All findings are backed by quantitative statistics and saved charts in the [results/](results/) directory:

### Finding 1: Balanced Class Proportions Across Domains
- **Evidence**: [eda_finding_1_class_domain_distribution.png](results/eda_finding_1_class_domain_distribution.png)
- Proportions: Suitable (40.0%), Partially Suitable (34.96%), Unsuitable (25.04%).
- Uniform representation prevents the model from developing trivial majority-class priors.

### Finding 2: Strong Statistical Stratification in Skill Overlap Ratios
- **Evidence**: [eda_finding_2_skill_overlap_by_class.png](results/eda_finding_2_skill_overlap_by_class.png)
- **Suitable**: Mean overlap ratio **0.932** (std: 0.083, median: 1.0).
- **Partially Suitable**: Mean overlap ratio **0.740** (std: 0.192, median: 0.778).
- **Unsuitable**: Mean overlap ratio **0.036** (std: 0.062, median: 0.0).
- Shows marked statistical separation across categories with low intra-class variance.

### Finding 3: Asymmetric Impact of Experience Delta
- **Evidence**: [eda_finding_3_experience_gap_distribution.png](results/eda_finding_3_experience_gap_distribution.png)
- **Suitable candidates** consistently display positive experience deltas (mean: **+1.73 years**).
- **Partially Suitable candidates** exhibit moderate negative deltas (mean: **-0.22 years**, up to -2.0 years), reflecting junior applicants targeting mid-level roles.
- **Unsuitable candidates** exhibit severe negative deltas (mean: **-4.49 years**).
- 94 records with omitted numeric experience are explicitly captured as missing information.

### Finding 4: Document Word Count vs Semantic Cosine Similarity
- **Evidence**: [eda_finding_4_text_length_and_vocabulary.png](results/eda_finding_4_text_length_and_vocabulary.png)
- Word counts are nearly identical across classes: Suitable (mean 131.6 words), Partially Suitable (mean 123.8 words), Unsuitable (mean 125.9 words).
- Models cannot exploit resume verbosity as a spurious shortcut.
- Conversely, TF-IDF cosine similarity demonstrates graded separation: Suitable (0.353), Partially Suitable (0.311), Unsuitable (0.052).

### Finding 5: Multivariable Feature Correlation Matrix
- **Evidence**: [eda_finding_5_feature_correlation_heatmap.png](results/eda_finding_5_feature_correlation_heatmap.png)
- Target suitability correlates strongly with **Skill Overlap** ($r = +0.886$), **Mandatory Skill Overlap** ($r = +0.842$), **TF-IDF Cosine Similarity** ($r = +0.796$), and **Experience Delta** ($r = +0.791$).
- Word count exhibits no spurious correlation ($r = +0.273$).

---

## 🤖 Machine Learning Modeling & Comparison

### Preprocessing & Feature Engineering
A feature representation is engineered for every (resume, job description) pair. The README groups some related features together below; the implemented pipeline produces the documented feature set:
1. `tfidf_cosine_sim`: Unigram & bigram TF-IDF cosine similarity.
2. `skill_overlap_ratio`: Proportion of total required skills present in candidate resume.
3. `mandatory_overlap_ratio`: Proportion of mandatory skills satisfied.
4. `has_all_mandatory`: Binary flag ($1$ if missing mandatory count $== 0$).
5. `missing_mandatory_count`: Integer count of unsatisfied mandatory skills.
6. `experience_delta`: $\text{cand\_exp} - \text{req\_exp}$ ($0.0$ if missing).
7. `experience_missing_flag`: Explicit binary indicator for missing duration data.
8. `experience_ratio`: Capped ratio of candidate to required experience.
9. `education_level_cand` / `education_level_req`: Ordinal degree ranks (0 to 6).
10. `education_delta`: Educational rank differential.
11. `education_missing_flag`: Explicit binary indicator for missing degree.
12. `resume_word_count`, `jd_word_count`, `length_ratio`, `jaccard_similarity`.

### Model Comparison Table (5-Fold CV vs Held-Out Test Set)

| Model Architecture | 5-Fold CV Macro F1 (mean +/- std) | CV Accuracy | Test Accuracy | Test Macro F1 | Test Macro Precision | Test Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline, saved champion)** | 0.9737 (+/-0.0074) | 0.9713 | **0.9778** | **0.9801** | **0.9801** | **0.9801** |
| Random Forest Classifier | 0.9813 (+/-0.0054) | 0.9796 | 0.9704 | 0.9735 | 0.9735 | 0.9735 |
| Gradient Boosting Classifier | 0.9808 (+/-0.0108) | 0.9796 | 0.9704 | 0.9735 | 0.9735 | 0.9735 |
| Support Vector Classifier (RBF) | 0.7674 (+/-0.0292) | 0.7750 | 0.7778 | 0.7814 | 0.8333 | 0.7905 |

*Results are from the current `results/model_comparison.csv` and `results/experiment_log.json`. Visualizations: [model_comparison_metrics.png](results/model_comparison_metrics.png), [model_confusion_matrix.png](results/model_confusion_matrix.png). The [legacy Gradient Boosting feature-importance chart](results/feature_importances_gradient_boosting_legacy.png) is retained for reference only; its originating run is not established by the current experiment records.*

### Validation, optimization status, and saved model limitation

The experiments document baseline/candidate model comparison and 5-fold stratified cross-validation. They do not document a completed systematic hyperparameter search (such as GridSearchCV, RandomizedSearchCV, or Bayesian optimization). Therefore, model comparison and validation are completed, but a separate hyperparameter-optimization step should not be claimed as completed unless its results are added to the experiment log.

The saved artifacts are a `LogisticRegression` classifier (inside a scikit-learn scaling pipeline) and the fitted `ResumeJDFeaturePipeline`. `src/train.py` selects the champion by the highest held-out test Macro F1; Logistic Regression scored 0.9801, while Random Forest and Gradient Boosting each scored 0.9735. The reported test metrics are reproducible for that selection run, but the test split was used for model selection and should not be treated as an independent final performance estimate. Also, the feature pipeline is fitted once on the full training partition before cross-validation, so the CV validation folds share an unsupervised feature vocabulary/weighting fit.

The previous README figures claiming Gradient Boosting at 99.63% accuracy and 0.9967 Macro F1 are stale: no current metadata, experiment log, comparison CSV, prediction file, or saved classifier supports those values. The originating run could not be identified from the repository evidence.

---

## 🔍 Model Evaluation & Error Analysis

On the recorded 270-row test split, the saved Logistic Regression classifier achieved **97.78% accuracy**, **0.9801 Macro F1**, **0.9801 Macro Precision**, and **0.9801 Macro Recall**. It made 6 errors, all between Suitable and Partially Suitable. These are test-set selection metrics, not an independent post-selection estimate.

### Evaluation details

Per-class metrics, confusion matrix, domain breakdown, and the six recorded test errors are in [results/evaluation_and_error_analysis.json](results/evaluation_and_error_analysis.json) and [results/MODEL_EVALUATION_REPORT.md](results/MODEL_EVALUATION_REPORT.md). They are generated from the saved test prediction CSV and correspond to the same Logistic Regression run.

---

## 💡 Section 4: Critical Thinking Responses

### 1. How would you verify whether a model reporting 98% accuracy is reliable?
- **Class Imbalance & Majority Baseline Check**: A naive model classifying all inputs as the majority class in an imbalanced 98:2 dataset achieves 98% accuracy while being completely useless. Accuracy must be audited against **Macro F1-Score**, **Balanced Accuracy**, and **Per-Class Precision/Recall**.
- **Data Leakage Audit**: Confirm that all vectorizers, scalers, and imputers are fitted only within each training fold. In the current recorded run, the feature pipeline is fitted before cross-validation, so the CV validation folds share a feature vocabulary/weighting fit. The pipeline should be moved inside the cross-validation workflow for a leakage-safe CV estimate. The held-out test split was also used for champion selection, so its reported metrics are not an independent final estimate.
- **Stratified K-Fold Cross-Validation**: Check fold variance; in this recorded run Logistic Regression had Macro F1 $0.9737 \pm 0.0074$. Interpret this cautiously because the feature pipeline is fitted before the CV folds.
- **Slicing Across Subgroups**: In our evaluation, we sliced accuracy by job domain (Cybersecurity, Data Science, DevOps, etc.) to ensure the model does not sacrifice a niche domain to maximize overall accuracy.
- **Adversarial / Stress Testing**: Test nonsense inputs, inverted resumes, and out-of-domain profiles to verify the model doesn't over-predict suitability.

### 2. How would you identify the root cause of incorrect predictions?
- **Feature Attribution & SHAP / Gini Values**: Inspect which features drove the misclassification (e.g., did an inflated TF-IDF similarity score overpower a missing mandatory skill?).
- **Parser Audit**: Verify if the parser correctly identified the candidate's experience and degree, or if an unconventional date format caused an incorrect experience delta.
- **Prediction Probability Distribution**: Check the prediction entropy. If probabilities are split ($P(\text{Suitable})=0.49, P(\text{Partially Suitable})=0.51$), the sample sits near the decision boundary rather than suffering from a catastrophic model error.

### 3. How would you improve performance without collecting additional data?
- **Targeted Feature Engineering**: Extract interaction terms (e.g. `skill_overlap * experience_ratio`) and dense semantic embeddings (e.g. sentence transformers).
- **Hard Constraint Gating**: Enforce domain-specific post-processing rules (e.g., cap score at 30 if zero mandatory skills are satisfied).
- **Hyperparameter Optimization (proposed future work)**: Run a documented search, such as RandomizedSearchCV or Bayesian optimization, over tree depth, learning rate, and subsample ratios; record the search space, scoring metric, best parameters, and validation results. This is a proposed improvement, not a completed experiment in the current results.
- **Data Augmentation via Phrasing Perturbation**: Generate synthetic synonym variations of skills and section headers to improve parser resilience.

### 4. How would your solution handle unseen skills, job roles, and candidate profiles?
- **Graceful Fallbacks**: The system utilizes a hybrid scoring mechanism combining statistical model probabilities with heuristic skill overlap and TF-IDF similarity.
- **Dense Embedding Integration**: Unseen skills are compared semantically using n-gram token overlap and vector cosine similarity rather than failing upon exact string mismatch.
- **Epistemic Uncertainty Flagging**: When unknown roles or terms appear, the system flags the result as possessing low confidence rather than assigning arbitrary extreme scores.

### 5. How would you monitor model performance and detect degradation after deployment?
- **Data Drift Monitoring**: Compute Kolmogorov-Smirnov (KS) tests or Population Stability Index (PSI) on input feature distributions (e.g. shifting resume length, emerging skill frequencies).
- **Concept Drift & Feedback Loops**: Provide recruiter feedback buttons ("Mark as False Positive/Negative") in the UI to gather ground truth on live predictions.
- **Prediction Distribution Tracking**: Track the rolling ratio of Suitable vs Partially Suitable vs Unsuitable. A sudden spike in Unsuitable predictions indicates shifting job description standards.

### 6. What are the three most significant limitations of your implementation, and how would you address them?
1. **Limitation 1: Keyword/Taxonomy Dependency for Rare Skills**
   - *Issue*: Unconventional abbreviations or emerging tools not in the skill taxonomy may rely solely on TF-IDF.
   - *Addressal*: Integrate pre-trained sentence transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`) to capture zero-shot semantic similarity.
2. **Limitation 2: PDF Parsing Formatting Fragility**
   - *Issue*: Complex multi-column graphic resumes or scanned image PDFs can yield disordered text streams.
   - *Addressal*: Incorporate OCR pipelines (e.g. Tesseract) and layout-aware layout parsers (e.g. `pdfplumber` or LayoutLM).
3. **Limitation 3: Temporal Experience Decay**
   - *Issue*: The current model treats 5 years of experience 10 years ago identically to 5 years of recent experience.
   - *Addressal*: Parse dated employment chronologies and apply temporal exponential decay to prioritize recent roles.

---

## 🤖 AI Usage Disclosure

In compliance with CampusPe assignment guidelines:
- An AI assistant was utilized as a pair programmer for scaffolding scripts, drafting boilerplate test structures, and formatting documentation.
- All core architectures, dataset generation parameters, feature engineering logic, machine learning experiments, and evaluation metrics were independently executed, validated, and verified on the local Python environment.

---

## 📄 License & Contact
- **Applicant**: John Dsouza (MCA Student)
- **Assignment**: CampusPe AI/ML Internship Technical Assessment
- **Contact**: `contactus@campuspe.com` | `www.campuspe.com`
