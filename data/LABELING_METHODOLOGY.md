# Labeling Methodology: Ground-Truth Assignment Rubric

**Dataset**: CampusPe Resume–Job Description Benchmark Dataset  
**Objective**: Establish an objective, reproducible, and explainable labeling taxonomy separating candidate suitability into three discrete tiers.

---

## 🎯 The Three-Tier Classification Taxonomy

```mermaid
flowchart TD
    Start["Candidate-Job Pair Input"] --> CheckDomain{"Domain Relevant & Technical?"}
    CheckDomain -- No --> Uns["Unsuitable"]
    CheckDomain -- Yes --> CheckMandatory{"All Mandatory Skills Present?"}
    
    CheckMandatory -- "0 Mandatory Skills" --> Uns
    CheckMandatory -- "1 Mandatory Missing" --> Part["Partially Suitable"]
    CheckMandatory -- "All Mandatory Present" --> CheckExp{"Experience Assessment"}
    
    CheckExp -- "Deficit > 3.0 Years" --> Uns
    CheckExp -- "Deficit 0.5 - 2.5 Years" --> Part
    CheckExp -- "Unstated Duration" --> Part
    CheckExp -- "Meets or Exceeds (Delta >= 0)" --> CheckSkills{"General Skill Overlap"}
    
    CheckSkills -- "Overlap >= 80% & Degree Met" --> Sut["Suitable"]
    CheckSkills -- "Overlap 40% - 79% or Degree Gap" --> Part
    CheckSkills -- "Overlap < 40%" --> Uns
```

---

## 📐 Detailed Decision Criteria

### 1. Tier 1: Suitable (`Suitable`)
A candidate-job pair is labeled **Suitable** if and only if **all** of the following conditions are met:
1. **Mandatory Skills**: 100% of mandatory competencies specified in the job description are present in the candidate's resume.
2. **General Skills Overlap**: The candidate possesses $\ge 80\%$ of all desired technical competencies.
3. **Experience Duration**: Candidate experience meets or exceeds the required threshold ($\Delta_{\text{exp}} = \text{cand\_exp} - \text{req\_exp} \ge 0.0\text{ years}$).
4. **Educational Alignment**: Candidate holds a degree equivalent to or higher than the minimum requirement (e.g., MCA or B.Tech for a software engineering role).

---

### 2. Tier 2: Partially Suitable (`Partially Suitable`)
A candidate-job pair is labeled **Partially Suitable** when the candidate demonstrates genuine potential or core capability but exhibits a specific identifiable gap:
1. **Experience Shortfall**: Candidate possesses 100% of mandatory skills but has an experience gap between 0.5 and 2.5 years (e.g., a junior candidate with 1.5 years applying for a 3-year role).
2. **Single Mandatory Omission**: Candidate meets experience requirements and has high general overlap, but is missing exactly 1 mandatory competency.
3. **Moderate Skill Overlap**: Candidate satisfies core language requirements but only covers 40% to 75% of broader tools.
4. **Epistemic Uncertainty (Unstated Duration)**: Candidate resume clearly demonstrates relevant technical projects and mandatory tools, but does not explicitly state numeric years of employment.
5. **Qualification Gap**: Candidate possesses required technical competencies but holds a diploma rather than a full bachelor's/master's degree.

---

### 3. Tier 3: Unsuitable (`Unsuitable`)
A candidate-job pair is labeled **Unsuitable** when there is a severe fundamental mismatch:
1. **Non-Technical Background**: Candidate profile comes from an unrelated domain (e.g., Accountant, Nurse, Retail Sales) applying for an engineering or data science position.
2. **Cross-Domain Disjoint**: Candidate is specialized in one technical domain with zero overlap with the target role (e.g., Cybersecurity specialist with no web skills applying for a Frontend React Lead).
3. **Missing All Mandatory Requirements**: Candidate lacks all required core competencies.
4. **Extreme Seniority Disparity**: Entry-level fresher ($<0.5$ years) applying for a Principal / Lead Architect role requiring 8+ to 10+ years of enterprise architecture.

---

## ⚖️ Epistemic Rule: Missing Information vs Confirmed Mismatch

In real-world hiring, an applicant omitting their total years or degree is fundamentally distinct from an applicant with a confirmed 5-year experience deficit or non-technical degree.

| Scenario | Candidate Attribute | Job Requirement | Ground-Truth Classification | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Confirmed Mismatch** | 1.0 Year Experience | 5.0 Years Required | **Partially Suitable / Unsuitable** | Explicit 4-year deficit confirmed. |
| **Missing Information** | Not Stated in Resume | 3.0 Years Required | **Partially Suitable** | Epistemic uncertainty; must prompt recruiter inspection rather than automatic rejection. |
| **Confirmed Match** | 4.0 Years Experience | 3.0 Years Required | **Suitable** | Requirement fully satisfied (+1.0 yr). |
