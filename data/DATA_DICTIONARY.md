# Data Dictionary: CampusPe Resume–Job Description Benchmark Dataset

**Dataset File**: `data/synthetic_resume_job_dataset.csv` (and compatibility alias `data/raw_dataset.csv`)  
**Data Type**: Synthetic Machine Learning Benchmark  
**Total Records**: 1,350 pairs  
**Number of Columns**: 15  

---

## 📋 Schema Definition

| Column Name | Data Type | Nullable | Description | Example Value |
| :--- | :--- | :---: | :--- | :--- |
| `pair_id` | String (Unique) | No | Unique identifier for each candidate–job evaluation pair. | `PAIR_SUT_0042` |
| `job_domain` | String (Categorical) | No | High-level technical or non-technical industry domain. | `Data Science / ML` |
| `job_title` | String | No | Target position title specified in the job posting. | `Machine Learning Engineer` |
| `suitability` | String (Categorical) | No | Ground-truth suitability classification target (`Suitable`, `Partially Suitable`, `Unsuitable`). | `Suitable` |
| `candidate_name` | String | No | Synthetic candidate name identifier. | `Aarav Sharma` |
| `candidate_skills` | JSON Array (String) | No | Serialized JSON list of skills explicitly possessed by candidate. | `["Python", "PyTorch", "SQL"]` |
| `required_skills` | JSON Array (String) | No | Serialized JSON list of skills requested in the job description. | `["Python", "Machine Learning", "Docker"]` |
| `mandatory_skills` | JSON Array (String) | No | Subset of required skills designated as strictly mandatory. | `["Python", "Machine Learning", "SQL"]` |
| `candidate_experience_years`| Float | **Yes** | Total years of relevant professional experience. `NaN` represents unstated duration. | `3.5` (or `NaN`) |
| `required_experience_years` | Float | No | Minimum years of professional experience required by job description. | `2.0` |
| `candidate_education` | String | No | Candidate's highest educational qualification or degree. | `MCA` |
| `required_education` | String | No | Minimum educational degree specified in job description. | `B.Tech in Computer Science` |
| `resume_text` | Text (String) | No | Full unstructured resume text containing Summary, Skills, Experience, and Education sections. | `"John Dsouza \| john@... SUMMARY: ..."` |
| `job_description` | Text (String) | No | Full unstructured job description text containing Overview, Mandatory Requirements, and Desired Skills. | `"JOB TITLE: Machine Learning... MANDATORY: ..."` |
| `ground_truth_reason` | String | No | Human-readable explanation justifying the assigned suitability label. | `"Candidate possesses all mandatory skills..."` |

---

## 🔍 Value Encodings & Ranges

### 1. `suitability` Target Classes
- `Suitable`: Full alignment across skills, mandatory requirements, experience, and education.
- `Partially Suitable`: Core competencies present with either an experience deficit, 1 missing requirement, moderate overlap, or unstated duration.
- `Unsuitable`: Severe mismatch, non-technical profile, or complete absence of mandatory skills.

### 2. `job_domain` Categories
- `Data Science / ML`
- `Full Stack / Backend`
- `DevOps / Cloud`
- `Data Engineering`
- `Cybersecurity`
- `QA / Test Automation`
- `Product Management`
- `Non-Tech Unrelated` (Negative Control Group)

### 3. Missing Value Handling (`candidate_experience_years`)
- `candidate_experience_years` is intentionally null in **94 records** (~7% of dataset).
- **Purpose**: Prevents models from conflating "omitted duration" with "zero experience" or "confirmed rejection".
