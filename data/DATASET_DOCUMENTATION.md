# Dataset Documentation: Source, License, Assumptions, Limitations & Biases

**Dataset Name**: CampusPe Synthetic Resume–Job Description Benchmark Dataset  
**Author**: John Dsouza (MCA Candidate)  
**Task**: CampusPe AI/ML Internship Technical Assessment  

---

## 📢 Synthetic Data Disclaimer

> **IMPORTANT NOTICE:**  
> This dataset is **100% synthetically generated** using reproducible algorithmic templates and combinatorial skill permutations. It was created exclusively for the purpose of training, benchmarking, and evaluating machine learning algorithms for candidate-job suitability prediction.  
> **It does not contain personal identifiable information (PII) of real individuals, nor does it represent actual hiring decisions or commercial employment outcomes of CampusPe or any other enterprise.**

---

## 📜 Dataset Source & License

- **Creation Method**: Programmatic generation via `src/data_generator.py` with fixed random seed (`SEED = 42`).
- **Data Source**: Independently authored templates based on standardized industry job descriptions and resume formats.
- **License**: **MIT License** / **Creative Commons Attribution 4.0 International (CC-BY-4.0)**.
  - Permitted for academic, evaluation, and educational testing.
  - No commercial rights or warranties implied.

---

## 🧠 Core Assumptions

1. **Standardized Role Taxonomy**: Assumes modern software engineering and data disciplines adhere to recognized core competencies (e.g., Python, SQL, and Scikit-learn for Data Science; Docker, Kubernetes, and Linux for DevOps).
2. **Explicit Skill Representation**: Assumes candidates enumerate their primary technical competencies in their skills, project descriptions, or employment sections.
3. **Linear Seniority Hierarchy**: Assumes job levels correlate with demonstrable years of hands-on technical experience (Fresher: 0–1 yr; Junior: 1–3 yrs; Mid: 3–6 yrs; Senior: 6+ yrs).
4. **Degree Equivalence**: Assumes MCA (Master of Computer Applications) and B.Tech / B.E in Computer Science serve as functionally equivalent foundational technical credentials in the Indian tech hiring ecosystem.

---

## ⚠️ Dataset Limitations

1. **Synthetic Stylistic Homogeneity**:
   - *Limitation*: Although text contains varied phrasing, synonyms, and abbreviations, synthetic generation lacks the full idiosyncratic diversity, stylistic quirks, typographical errors, and informal phrasing of real human applicants.
   - *Impact*: Models may exhibit higher confidence on synthetic templates than on noisy real-world documents.
2. **Non-Visual Text Extraction**:
   - *Limitation*: The dataset represents parsed linear text and does not capture multi-column layout artifacts, graphic callout boxes, or image-embedded text from visual resumes.
   - *Impact*: PDF parsing quality in production will depend on the upstream text extractor (e.g., `pypdf` or OCR).
3. **Limited Coverage of Rare Niche Stacks**:
   - *Limitation*: Focuses on 8 primary software and data engineering disciplines. Ultra-specialized domains (e.g., embedded hardware firmware, bio-informatics, ASIC chip design) are not represented in this benchmark.

---

## ⚖️ Bias Considerations & Mitigation Strategies

### 1. Demographic & Socioeconomic Neutrality
- **Risk**: Predictive models learning spurious associations between candidate names, gender, or geographic background and job suitability.
- **Mitigation in Dataset**:
  - Candidate names in the dataset are synthetically generated and **explicitly excluded** from the feature engineering pipeline (`src/feature_engineering.py`).
  - The model does not ingest candidate names, emails, phone numbers, or addresses into its feature vectors or TF-IDF matrix.

### 2. Verbosity & Document Length Bias
- **Risk**: Resume models often learn that longer, wordier resumes indicate better candidates, penalizing concise applicants.
- **Mitigation in Dataset**:
  - The dataset strictly controls word count across all three classes (Suitable: mean 131.6 words; Partially Suitable: mean 123.8 words; Unsuitable: mean 125.9 words).
  - EDA confirms correlation between word count and suitability is near zero ($r = 0.02$).

### 3. Majority-Class Bias
- **Risk**: Class imbalance leading to inflated accuracy through trivial majority-class prediction.
- **Mitigation in Dataset**:
  - Balanced distribution: Suitable (40.0%), Partially Suitable (34.96%), Unsuitable (25.04%).
  - Models are evaluated using **Macro F1-Score** rather than raw accuracy.

### 4. Overfitting to Keyword Presence
- **Risk**: Models behaving like rigid boolean keyword filters rather than contextual ML models.
- **Mitigation in Dataset**:
  - Includes edge cases where candidates possess all keywords but have severe experience deficits (Unsuitable), or possess high experience with partial skill overlap (Partially Suitable).
